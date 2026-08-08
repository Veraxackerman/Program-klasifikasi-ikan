# Folder Model

Letakkan file model hasil training di sini dengan nama:

```
klasifikasi_ikan_mobilenetv2.h5
```

File ini **tidak disertakan** dalam paket karena ukurannya besar.
Ekspor model dari notebook training (`klasifikasi_ikan_classweight.ipynb`)
menggunakan:

```python
model.save("model/klasifikasi_ikan_mobilenetv2.h5")
```

lalu unggah file `.h5` tersebut ke folder `model/` pada repository sebelum
melakukan deploy ke Streamlit Community Cloud.
