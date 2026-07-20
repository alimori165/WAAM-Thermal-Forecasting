# راهنمای دقیق انتشار پروژه در GitHub

## ۱. نام و توضیح مخزن

نام پیشنهادی:

```text
WAAM-Thermal-Forecasting
```

توضیح بخش About:

```text
Leakage-aware WAAM thermal forecasting with real thermocouple data, physics-guided models, inverse PINNs, and safety-gated cross-build adaptation.
```

مخزن را در ابتدا `Public` یا در صورت نیاز به بررسی مجوز داده‌ها `Private` ایجاد کن. گزینه ایجاد خودکار README، .gitignore و License را فعال نکن؛ همه این فایل‌ها داخل بسته آماده هستند.

## ۲. کنترل پیش از انتشار

در پوشه پروژه اجرا کن:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e .
pytest -q
python scripts/validate_repository.py
```

باید نتیجه زیر را ببینی:

```text
51 passed
```

همچنین بررسی کن که هیچ فایل منفردی بیش از 100 MB نباشد. جدول ردیفی بزرگ Stage 4.5 در Git ثبت نمی‌شود و هنگام اجرای Stage 4.5 به‌صورت `.csv.gz` محلی ساخته می‌شود.

## ۳. ساخت مخزن محلی و اولین commit

```powershell
git init
git branch -M main
git add .
git status
git commit -m "Release audited WAAM thermal forecasting pipeline v1.5.0"
```

سپس آدرس مخزن GitHub را جایگزین کن:

```powershell
git remote add origin https://github.com/YOUR_USERNAME/WAAM-Thermal-Forecasting.git
git push -u origin main
```

## ۴. تنظیمات صفحه GitHub

در بخش About، توضیح پیشنهادی و Topicهای موجود در `docs/REPOSITORY_METADATA.md` را قرار بده.

فایل زیر را برای Social Preview بارگذاری کن:

```text
assets/social-preview.png
```

## ۵. ساخت Release

از بخش `Releases → Draft a new release`:

- Tag: `v1.5.0`
- Target: `main`
- Title: `WAAM Thermal Forecasting v1.5.0 — Final Audited Research Release`
- متن: محتوای فایل `RELEASE_NOTES_v1.5.0.md`

گزینه `Set as the latest release` را فعال کن.

## ۶. ارجاع و DOI

فایل `CITATION.cff` باعث می‌شود دکمه `Cite this repository` در GitHub نمایش داده شود. برای DOI می‌توان بعداً مخزن را به Zenodo متصل کرد و پس از ساخت Release، DOI نسخه و DOI مفهومی را به README و CITATION.cff افزود.

## ۷. نکات مهم علمی

در معرفی پروژه ادعا نکن که میدان کامل سه‌بعدی دما اعتبارسنجی شده است. عبارت درست:

```text
Sensor-constrained, physics-consistent temperature reconstruction near the instrumented mid-plane; full-field spatial validation remains future work.
```

مدل اصلی پروژه برای پیش‌بینی رویداد بعدی `PhysicsResidualRidgeCausal` است. PINN بخش پژوهشی مهمی است، اما برای انتقال بین buildها فقط پشت causal fallback و uncertainty gate استفاده می‌شود.

## ۸. قبل از عمومی‌کردن داده‌ها

فایل `docs/DATA_AVAILABILITY.md` و مجوز `DATA_LICENSE.md` را بررسی کن. اگر محدودیت دانشگاهی یا مالکیت داده وجود دارد، داده خام و عکس‌ها را از نسخه عمومی حذف کن و فقط کد، تنظیمات، جدول‌های سطح رویداد و خروجی‌های کلیدی را منتشر کن.
