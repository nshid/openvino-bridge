import sys, openvino as ov
print("start", flush=True)
c=ov.Core(); m=c.read_model(sys.argv[1]); print("loaded",len(m.get_ops()),flush=True); c.compile_model(m,"CPU"); print("compiled",flush=True)