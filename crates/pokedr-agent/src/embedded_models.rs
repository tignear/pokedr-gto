//! Optional compile-time embedded certified neural models (`--features embed-models`).
//!
//! When built with `--features embed-models`, the 7 certified release models (~13.5 MiB total)
//! are baked straight into the binary via `include_bytes!` and loaded directly from RAM with
//! zero external files on disk. Explicit CLI/env overrides still take precedence.

use crate::multiway_flop_vnet::MultiwayFlopEndNet;
use crate::multiway_preflop_vnet::MultiwayPreflopFlopAvgNet;
use crate::preflop_solver::PreflopBlueprint;
use crate::preflop_vnet::PreflopFlopAvgNet;
use crate::sizing_prior::AcmSizingPriorNet;
use crate::value_net::ValueNetLeafEvaluator;
use std::sync::Arc;

#[cfg(feature = "embed-models")]
mod raw {
    include!(concat!(env!("OUT_DIR"), "/embedded_models_gen.rs"));
}

/// True when this binary was compiled with `--features embed-models`.
pub const IS_EMBEDDED: bool = cfg!(feature = "embed-models");

pub fn pfvn_bytes() -> Option<(&'static str, &'static [u8])> {
    #[cfg(feature = "embed-models")]
    {
        Some((raw::PFVN_NAME, raw::PFVN_BYTES))
    }
    #[cfg(not(feature = "embed-models"))]
    {
        None
    }
}

pub fn pfvn_3w_bytes() -> Option<(&'static str, &'static [u8])> {
    #[cfg(feature = "embed-models")]
    {
        raw::PFVN_3W
    }
    #[cfg(not(feature = "embed-models"))]
    {
        None
    }
}

pub fn mw_flop_vnet_bytes() -> Option<(&'static str, &'static [u8])> {
    #[cfg(feature = "embed-models")]
    {
        raw::MW_FLOP_VNET
    }
    #[cfg(not(feature = "embed-models"))]
    {
        None
    }
}

pub fn flop_vnet_bytes() -> Option<(&'static str, &'static [u8])> {
    #[cfg(feature = "embed-models")]
    {
        Some((raw::FLOP_VNET_NAME, raw::FLOP_VNET_BYTES))
    }
    #[cfg(not(feature = "embed-models"))]
    {
        None
    }
}

pub fn flop_critic_bytes() -> Option<(&'static str, &'static [u8])> {
    #[cfg(feature = "embed-models")]
    {
        Some((raw::FLOP_CRITIC_NAME, raw::FLOP_CRITIC_BYTES))
    }
    #[cfg(not(feature = "embed-models"))]
    {
        None
    }
}

pub fn turn_critic_bytes() -> Option<(&'static str, &'static [u8])> {
    #[cfg(feature = "embed-models")]
    {
        Some((raw::TURN_CRITIC_NAME, raw::TURN_CRITIC_BYTES))
    }
    #[cfg(not(feature = "embed-models"))]
    {
        None
    }
}

pub fn safe_turn_vnet_bytes() -> Option<(&'static str, &'static [u8])> {
    #[cfg(feature = "embed-models")]
    {
        Some((raw::SAFE_TURN_VNET_NAME, raw::SAFE_TURN_VNET_BYTES))
    }
    #[cfg(not(feature = "embed-models"))]
    {
        None
    }
}

pub fn safe_river_vnet_bytes() -> Option<(&'static str, &'static [u8])> {
    #[cfg(feature = "embed-models")]
    {
        Some((raw::SAFE_RIVER_VNET_NAME, raw::SAFE_RIVER_VNET_BYTES))
    }
    #[cfg(not(feature = "embed-models"))]
    {
        None
    }
}

pub fn preflop_bp_200bb_bytes() -> Option<(&'static str, &'static [u8])> {
    #[cfg(feature = "embed-models")]
    {
        Some((raw::PREFLOP_BP_200BB_NAME, raw::PREFLOP_BP_200BB_BYTES))
    }
    #[cfg(not(feature = "embed-models"))]
    {
        None
    }
}

pub fn load_embedded_pfvn() -> Option<Result<Arc<PreflopFlopAvgNet>, String>> {
    pfvn_bytes().map(|(_, b)| PreflopFlopAvgNet::load_bytes(b).map(Arc::new))
}

pub fn load_embedded_pfvn_3w() -> Option<Result<Arc<MultiwayPreflopFlopAvgNet>, String>> {
    pfvn_3w_bytes().map(|(_, b)| MultiwayPreflopFlopAvgNet::load_bytes(b).map(Arc::new))
}

pub fn load_embedded_mw_flop_vnet() -> Option<Result<Arc<MultiwayFlopEndNet>, String>> {
    mw_flop_vnet_bytes().map(|(_, b)| MultiwayFlopEndNet::load_bytes(b).map(Arc::new))
}

pub fn load_embedded_flop_vnet() -> Option<Result<Arc<ValueNetLeafEvaluator>, String>> {
    flop_vnet_bytes().map(|(_, b)| ValueNetLeafEvaluator::load_bytes(b).map(Arc::new))
}

pub fn load_embedded_flop_critic() -> Option<Result<Arc<AcmSizingPriorNet>, String>> {
    flop_critic_bytes().map(|(_, b)| AcmSizingPriorNet::load_bytes(b).map(Arc::new))
}

pub fn load_embedded_turn_critic() -> Option<Result<Arc<AcmSizingPriorNet>, String>> {
    turn_critic_bytes().map(|(_, b)| AcmSizingPriorNet::load_bytes(b).map(Arc::new))
}

pub fn load_embedded_safe_turn_vnet() -> Option<Result<Arc<ValueNetLeafEvaluator>, String>> {
    safe_turn_vnet_bytes().map(|(_, b)| ValueNetLeafEvaluator::load_bytes(b).map(Arc::new))
}

pub fn load_embedded_safe_river_vnet() -> Option<Result<Arc<ValueNetLeafEvaluator>, String>> {
    safe_river_vnet_bytes().map(|(_, b)| ValueNetLeafEvaluator::load_bytes(b).map(Arc::new))
}

pub fn load_embedded_preflop_bp_200bb() -> Option<Result<Arc<PreflopBlueprint>, String>> {
    preflop_bp_200bb_bytes().map(|(_, b)| PreflopBlueprint::load_bytes(b).map(Arc::new))
}
