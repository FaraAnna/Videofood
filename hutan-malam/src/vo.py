"""VO Bahasa Melayu: TTS sumber terbuka Supertonic (sherpa-onnx), beberapa take, pilih ikut ASR.
python vo.py <folder_model_tts> <folder_out> <baris> [take]"""
import sherpa_onnx as so,soundfile as sf,sys,os
LINES=["Bila malam tiba, hutan ini mula menyala.","Cendawan, bercahaya dalam gelap.","Setiap titis, membawa kehidupan.","Kelip-kelip berdenyut serentak, seperti satu jantung.","Dan sekali-sekala, Raflesia mekar. Hanya untuk beberapa hari.","Hutan hujan Malaysia. Tidak pernah benar-benar tidur."]
d,o=sys.argv[1:3]; os.makedirs(o,exist_ok=True)
t=so.OfflineTts(so.OfflineTtsConfig(model=so.OfflineTtsModelConfig(supertonic=so.OfflineTtsSupertonicModelConfig(duration_predictor=d+'/duration_predictor.int8.onnx',text_encoder=d+'/text_encoder.int8.onnx',vector_estimator=d+'/vector_estimator.int8.onnx',vocoder=d+'/vocoder.int8.onnx',tts_json=d+'/tts.json',unicode_indexer=d+'/unicode_indexer.bin',voice_style=d+'/voice.bin'),num_threads=1)))
for i in map(int,sys.argv[3].split(',')):
    for k in range(int(sys.argv[4]) if len(sys.argv)>4 else 1):
        g=so.GenerationConfig(); g.sid=9; g.num_steps=12; g.speed=[.96,.98,1.,1.,.99,.99][i]-.03*(k%3); g.extra={'lang':'id','seed':str(k+1)}
        a=t.generate(LINES[i],g); sf.write(f'{o}/{i}_{k}.wav',a.samples,a.sample_rate)
