#!/bin/sh
# Builds ../Final_Report.pdf from Final_Report.md (needs pandoc and Google Chrome).
set -e
cd "$(dirname "$0")"
pandoc Final_Report.md -s --mathml --css style.css --embed-resources -o Final_Report.html
CHROME="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
"$CHROME" --headless --disable-gpu --no-pdf-header-footer \
  --print-to-pdf=../Final_Report.pdf "file://$(pwd)/Final_Report.html"
rm Final_Report.html
echo "Wrote ../Final_Report.pdf"
