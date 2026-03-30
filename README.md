# Object Tracker — Realtime Camera AI

Prototype nhận diện vật thể realtime chạy hoàn toàn trên browser, không cần server.

**Stack:** Next.js 14 · TypeScript · TensorFlow.js · COCO-SSD (mobilenet_v2)

---

## Chạy local

```bash
npm install
npm run dev
# → http://localhost:3000
```

Mở trên điện thoại: dùng IP local (vd `http://192.168.x.x:3000`)  
**Lưu ý:** Camera API yêu cầu HTTPS hoặc localhost. Khi test qua IP LAN cần dùng ngrok hoặc deploy lên Vercel.

---

## Deploy lên Vercel (khuyên dùng — miễn phí)

1. Push code lên GitHub
2. Vào [vercel.com](https://vercel.com) → Import repo
3. Vercel tự detect Next.js → Deploy
4. Nhận URL `https://xxx.vercel.app` → mở trên điện thoại là dùng được

```bash
# Hoặc dùng Vercel CLI
npm i -g vercel
vercel
```

**Lưu ý quan trọng:** Xoá `output: 'export'` trong `next.config.js` nếu deploy lên Vercel  
(static export chỉ cần khi host trên Netlify/GitHub Pages)

---

## Deploy lên Netlify / GitHub Pages (static)

```bash
npm run build   # tạo thư mục /out
# Upload thư mục /out lên Netlify Drop hoặc GitHub Pages
```

---

## Cấu trúc

```
app/
  layout.tsx          # viewport meta, PWA tags
  page.tsx            # dynamic import ObjectTracker
  ObjectTracker.tsx   # toàn bộ UI + camera + detection logic
public/
  manifest.json       # PWA manifest (Add to Home Screen)
```

---

## Tính năng

- Nhận diện 80 loại object (người, xe, đồ vật...)
- Bounding box + corner marker cho vật thể gần nhất
- Direction hint thời gian thực (đi thẳng / rẽ trái / rẽ phải)
- Flip camera trước/sau
- FPS counter
- Safe area inset (iPhone notch/Dynamic Island)
- PWA-ready: Add to Home Screen → mở như app native

---

## Upgrade ideas

- Swap COCO-SSD → custom TFLite model train riêng cho xe đạp/xe máy
- Thêm object ID tracking (giữ ID ổn định qua frame bằng IoU matching)  
- Integrate QR scanning (jsQR hoặc ZXing)
- Haptic feedback khi lock target
# tngotest
