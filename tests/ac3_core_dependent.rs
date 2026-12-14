//! A "7.1" E-AC-3 track whose access units are a base AC-3 5.1 syncframe
//! followed by an E-AC-3 dependent substream (the Blu-ray / streaming
//! "AC-3 core" layout). The container declares 8 channels; the decoder
//! takes the base AC-3 path and outputs the core's 6. `output_params` must
//! describe the 6 so a consumer does not read the bytes as 8 channels.

mod common;

use common::es::{encode_packets, strmtyp, syncframes, test_pcm};
use oxideav_core::{
    AudioFrame, CodecId, CodecParameters, Error, Frame, Packet, SampleFormat, TimeBase,
};

const RATE: u32 = 48_000;
const FRAMES: usize = 8;

fn ac3_51_frames() -> Vec<Vec<u8>> {
    let mut params = CodecParameters::audio(CodecId::new(oxideav_ac3::CODEC_ID_STR));
    params.sample_rate = Some(RATE);
    params.channels = Some(6);
    params.sample_format = Some(SampleFormat::S16);
    params.bit_rate = Some(448_000);
    let mut enc = oxideav_ac3::encoder::make_encoder(&params).expect("ac3 make_encoder");
    let pcm = test_pcm(6, RATE, FRAMES * 1536, 3);
    enc.send_frame(&Frame::Audio(AudioFrame {
        samples: (pcm.len() / 6) as u32,
        pts: Some(0),
        data: vec![pcm.iter().flat_map(|v| v.to_le_bytes()).collect()],
    }))
    .expect("send_frame");
    enc.flush().expect("flush");
    let mut out = Vec::new();
    loop {
        match enc.receive_packet() {
            Ok(pkt) => out.push(pkt.data),
            Err(Error::NeedMore) | Err(Error::Eof) => break,
            Err(e) => panic!("receive_packet: {e:?}"),
        }
    }
    out
}

fn dependent_frames() -> Vec<Vec<u8>> {
    let pcm = test_pcm(8, RATE, FRAMES * 1536, 5);
    encode_packets(8, RATE, 576_000, &[], &pcm)
        .iter()
        .filter_map(|p| {
            syncframes(p)
                .into_iter()
                .map(|r| p[r].to_vec())
                .find(|f| strmtyp(f) == 1)
        })
        .collect()
}

fn decode_all(
    params: &CodecParameters,
    packets: &[Vec<u8>],
) -> Vec<(AudioFrame, Option<CodecParameters>)> {
    let mut dec = oxideav_ac3::decoder::make_eac3_decoder(params).expect("make_eac3_decoder");
    let mut out = Vec::new();
    for (i, p) in packets.iter().enumerate() {
        let mut pkt = Packet::new(0, TimeBase::new(1, RATE as i64), p.clone());
        pkt.pts = Some(i as i64 * 1536);
        dec.send_packet(&pkt).expect("send_packet");
        while let Ok(Frame::Audio(af)) = dec.receive_frame() {
            out.push((af, dec.output_params()));
        }
    }
    dec.flush().expect("flush");
    while let Ok(Frame::Audio(af)) = dec.receive_frame() {
        out.push((af, dec.output_params()));
    }
    out
}

#[test]
fn ac3_core_with_dependent_substream_describes_the_channels_it_outputs() {
    let core = ac3_51_frames();
    let deps = dependent_frames();
    assert!(
        core.len() >= FRAMES && deps.len() >= FRAMES,
        "fixture frames"
    );
    let units: Vec<Vec<u8>> = core
        .iter()
        .zip(&deps)
        .take(FRAMES)
        .map(|(c, d)| [c.as_slice(), d.as_slice()].concat())
        .collect();

    for format in [SampleFormat::F32, SampleFormat::S16] {
        // What a Matroska track of this kind declares.
        let mut params = CodecParameters::audio(CodecId::new(oxideav_ac3::CODEC_ID_STR_EAC3));
        params.sample_rate = Some(RATE);
        params.channels = Some(8);
        params.sample_format = Some(format);

        let frames = decode_all(&params, &units);
        assert!(!frames.is_empty(), "{format:?}: decoded frames");
        for (af, described) in &frames {
            let described = described.as_ref().expect("output shape is described");
            let channels = usize::from(described.channels.expect("channels"));
            assert_eq!(described.sample_format, Some(format));
            assert_eq!(described.sample_rate, Some(RATE));
            assert_eq!(
                af.data[0].len(),
                af.samples as usize * channels * format.bytes_per_sample(),
                "{format:?}: frame bytes match the described shape"
            );
        }

        // The AC-3 core alone decodes to the same samples: the described
        // shape is the core's 5.1.
        let core_only = decode_all(&params, &core[..FRAMES].to_vec());
        assert_eq!(core_only.len(), frames.len());
        for ((a, da), (b, db)) in frames.iter().zip(&core_only) {
            assert_eq!(a.data, b.data);
            assert_eq!(da.as_ref().and_then(|p| p.channels), Some(6));
            assert_eq!(db.as_ref().and_then(|p| p.channels), Some(6));
        }
    }
}
