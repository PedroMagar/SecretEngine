use crate::config::ExpertRebalanceConfig;

#[derive(Debug, Clone, Copy)]
pub struct ExpertLocation {
    pub gpu_idx: usize,   // Índice lógico em device_ids
    pub local_slot: usize, // Índice do slot pré-alocado dentro daquela GPU
}

#[derive(Debug, Clone)]
pub struct SwapCommand {
    pub layer_idx: usize,
    pub hot_expert: usize,
    pub cold_expert: usize,
    pub from_gpu: usize,
    pub from_slot: usize,
    pub to_gpu: usize,
    pub to_slot: usize,
}

pub struct LayerExpertBalancer {
    pub layer_idx: usize,
    pub num_experts: usize,
    pub gpu_ratios: Vec<f32>,
    pub slot_capacities: Vec<usize>,
    /// Mapa O(1): expert_id -> (gpu_idx, local_slot)
    pub routing_table: Vec<ExpertLocation>,
    /// Média Móvel Exponencial (EMA) de ativações por expert
    pub ema_loads: Vec<f32>,
    pub tokens_since_check: usize,
    pub cfg: ExpertRebalanceConfig,
}

impl LayerExpertBalancer {
    pub fn new(
        layer_idx: usize,
        num_experts: usize,
        raw_ratios: &[f32],
        cfg: ExpertRebalanceConfig,
    ) -> Self {
        let sum: f32 = raw_ratios.iter().sum();
        let gpu_ratios: Vec<f32> = raw_ratios.iter().map(|r| r / sum).collect();

        // Calcula quantidade proporcional de slots de experts por GPU
        let mut slot_capacities: Vec<usize> = gpu_ratios
            .iter()
            .map(|&r| (r * num_experts as f32).floor() as usize)
            .collect();

        let assigned: usize = slot_capacities.iter().sum();
        if assigned < num_experts {
            // Atribui o resto à GPU de maior capacidade (ex.: CMP 170HX)
            let best_gpu = gpu_ratios
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .map(|(i, _)| i)
                .unwrap_or(0);
            slot_capacities[best_gpu] += num_experts - assigned;
        }

        // Posicionamento inicial proporcional (experts de índice menor costumam ser os protegidos/mais quentes no REAM)
        let mut routing_table = Vec::with_capacity(num_experts);
        let mut cursor = 0;
        for (gpu_idx, &cap) in slot_capacities.iter().enumerate() {
            for local_slot in 0..cap {
                if cursor < num_experts {
                    routing_table.push(ExpertLocation { gpu_idx, local_slot });
                    cursor += 1;
                }
            }
        }

        Self {
            layer_idx,
            num_experts,
            gpu_ratios,
            slot_capacities,
            routing_table,
            ema_loads: vec![1.0 / num_experts as f32; num_experts],
            tokens_since_check: 0,
            cfg,
        }
    }

    /// Registra os experts escolhidos pelo router neste passo (suporta batch de MTP: K+1 tokens)
    pub fn record_activations(&mut self, selected_experts: &[usize], num_tokens: usize) {
        if !self.cfg.enabled {
            return;
        }
        let decay = self.cfg.ema_decay.powi(num_tokens as i32);
        for load in &mut self.ema_loads {
            *load *= decay;
        }
        let inc = 1.0 - self.cfg.ema_decay;
        for &exp_id in selected_experts {
            if exp_id < self.num_experts {
                self.ema_loads[exp_id] += inc;
            }
        }
        self.tokens_since_check += num_tokens;
    }

    /// Verifica se houve aglomeração prolongada e retorna planos de swap 1:1 para execução em background
    pub fn plan_rebalance(&mut self) -> Vec<SwapCommand> {
        if !self.cfg.enabled || self.tokens_since_check < self.cfg.check_interval_tokens {
            return Vec::new();
        }
        self.tokens_since_check = 0;

        let num_gpus = self.gpu_ratios.len();
        if num_gpus < 2 {
            return Vec::new();
        }

        let mut gpu_load = vec![0.0f32; num_gpus];
        for (exp_id, loc) in self.routing_table.iter().enumerate() {
            gpu_load[loc.gpu_idx] += self.ema_loads[exp_id];
        }
        let total_load: f32 = gpu_load.iter().sum::<f32>().max(1e-6);

        // Razão de sobrecarga: carga_real_relativa / capacidade_alvo
        let mut skew_ratios: Vec<(usize, f32)> = (0..num_gpus)
            .map(|g| {
                let actual_share = gpu_load[g] / total_load;
                (g, actual_share / self.gpu_ratios[g].max(1e-4))
            })
            .collect();

        skew_ratios.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        let (over_gpu, max_skew) = skew_ratios[0];
        let (under_gpu, min_skew) = *skew_ratios.last().unwrap();

        if max_skew < self.cfg.imbalance_threshold || over_gpu == under_gpu || min_skew >= 1.0 {
            return Vec::new();
        }

        // Ordena experts da GPU sobrecarregada (mais quentes primeiro) e da ociosa (mais frios primeiro)
        let mut hot_candidates: Vec<(usize, f32)> = self
            .routing_table
            .iter()
            .enumerate()
            .filter(|(_, loc)| loc.gpu_idx == over_gpu)
            .map(|(id, _)| (id, self.ema_loads[id]))
            .collect();
        hot_candidates.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

        let mut cold_candidates: Vec<(usize, f32)> = self
            .routing_table
            .iter()
            .enumerate()
            .filter(|(_, loc)| loc.gpu_idx == under_gpu)
            .map(|(id, _)| (id, self.ema_loads[id]))
            .collect();
        cold_candidates.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());

        let mut swaps = Vec::new();
        let pairs = self
            .cfg
            .max_swaps_per_check
            .min(hot_candidates.len())
            .min(cold_candidates.len());

        for i in 0..pairs {
            let (hot_id, hot_val) = hot_candidates[i];
            let (cold_id, cold_val) = cold_candidates[i];
            if hot_val <= cold_val * 1.25 {
                break;
            }
            let hot_loc = self.routing_table[hot_id];
            let cold_loc = self.routing_table[cold_id];

            swaps.push(SwapCommand {
                layer_idx: self.layer_idx,
                hot_expert: hot_id,
                cold_expert: cold_id,
                from_gpu: hot_loc.gpu_idx,
                from_slot: hot_loc.local_slot,
                to_gpu: cold_loc.gpu_idx,
                to_slot: cold_loc.local_slot,
            });
        }

        swaps
    }

    /// Atualiza o mapeamento lógico após o término da cópia DMA na stream secundária
    pub fn commit_swap(&mut self, cmd: &SwapCommand) {
        self.routing_table[cmd.hot_expert] = ExpertLocation {
            gpu_idx: cmd.to_gpu,
            local_slot: cmd.to_slot,
        };
        self.routing_table[cmd.cold_expert] = ExpertLocation {
            gpu_idx: cmd.from_gpu,
            local_slot: cmd.from_slot,
        };
    }
}