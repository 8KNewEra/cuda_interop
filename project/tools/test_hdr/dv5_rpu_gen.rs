// make_hdr.py の dv5_rpu に入れる RPU（Dolby Vision プロファイル 5 のコマごとの補正の情報）を作る。普段は要らない（作った中身は make_hdr.py にある）
//   cargo init && cargo add dolby_vision anyhow base64 && cargo run    （dolby_vision 3.5.0、MIT、quietvoid/dovi_tool）
//   補正の式を変えたら make_hdr.py の逆の式（dv5_store）も変える
use anyhow::Result;
use base64::prelude::*;
use dolby_vision::rpu::{
    dovi_rpu::DoviRpu, extension_metadata::blocks::*, generate::{GenerateConfig, GenerateProfile},
    rpu_data_mapping::{DoviMMRCurve, DoviMappingMethod, DoviPolynomialCurve}, vdr_dm_data::CmVersion,
};

fn fx(v: f64) -> (i64, u64) {           // 固定小数点（整数部と 23 ビットの小数部）
    let n = (v * 8388608.0).round() as i64;
    (n >> 23, (n & 0x7fffff) as u64)
}

fn poly(pieces: &[&[f64]]) -> DoviPolynomialCurve {
    let mut c = DoviPolynomialCurve { poly_order_minus1: vec![], linear_interp_flag: vec![], poly_coef_int: vec![], poly_coef: vec![] };
    for k in pieces {
        c.poly_order_minus1.push(k.len() as u64 - 2);
        c.linear_interp_flag.push(false);
        c.poly_coef_int.push(k.iter().map(|v| fx(*v).0).collect());
        c.poly_coef.push(k.iter().map(|v| fx(*v).1).collect());
    }
    c
}

fn mmr(constant: f64, orders: &[[f64; 7]]) -> DoviMMRCurve {   // 項: y, u, v, yu, yv, uv, yuv（2 段目はそれぞれの 2 乗）
    DoviMMRCurve {
        mmr_order_minus1: vec![orders.len() as u8 - 1],
        mmr_constant_int: vec![fx(constant).0],
        mmr_constant: vec![fx(constant).1],
        mmr_coef_int: vec![orders.iter().map(|o| o.iter().map(|v| fx(*v).0).collect()).collect()],
        mmr_coef: vec![orders.iter().map(|o| o.iter().map(|v| fx(*v).1).collect()).collect()],
    }
}

fn main() -> Result<()> {
    let cfg = GenerateConfig {
        cm_version: CmVersion::V40, profile: GenerateProfile::Profile5, long_play_mode: false, length: 1,
        source_min_pq: None, source_max_pq: None, l1_avg_pq_cm_version: None, level5: Default::default(),
        level6: Some(ExtMetadataBlockLevel6 { max_display_mastering_luminance: 1000, min_display_mastering_luminance: 1, max_content_light_level: 1000, max_frame_average_light_level: 400 }),
        level254: None, default_metadata_blocks: vec![], shots: vec![],
    };
    for kind in 0..3 {
        let mut r = DoviRpu::profile5_config(&cfg)?;
        let m = r.rpu_data_mapping.as_mut().unwrap();
        if kind >= 1 {                   // 輝度: 2 区間（0.8y / 0.2 + 0.8y^2）
            m.curves[0].num_pivots_minus2 = 1;
            m.curves[0].pivots = vec![0, 512, 511];
            m.curves[0].polynomial = Some(poly(&[&[0.0, 0.8], &[0.2, 0.0, 0.8]]));
        }
        for c in 1..3 {
            if kind == 1 { m.curves[c].polynomial = Some(poly(&[&[0.1, 0.8]])); }          // 色差: 0.1 + 0.8c
            if kind == 2 {                                                                 // 色差: 0.05 - 0.05y + 0.9c + 0.1yc + 0.04y^2
                let (mut a, mut b) = ([0.0; 7], [0.0; 7]);
                a[0] = -0.05; a[c] = 0.9; a[2 + c] = 0.1; b[0] = 0.04;
                m.curves[c].mapping_idc = DoviMappingMethod::MMR;
                m.curves[c].polynomial = None;
                m.curves[c].mmr = Some(mmr(0.05, &[a, b]));
            }
        }
        let nal = r.write_hevc_unspec62_nalu()?;
        DoviRpu::parse_unspec62_nalu(&nal)?;
        println!("{}", BASE64_STANDARD.encode(nal));
    }
    Ok(())
}
