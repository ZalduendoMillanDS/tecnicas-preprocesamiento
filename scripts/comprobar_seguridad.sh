#!/bin/sh
# Comprueba que no se publica nada personal ni secreto.
#
# Uso:
#   sh scripts/comprobar_seguridad.sh           -> revisa todos los archivos del repositorio
#   sh scripts/comprobar_seguridad.sh --staged  -> revisa solo lo preparado para el commit (hook)
#
# Bloquea: tipos de archivo con metadatos personales, archivos de más de 5 MB, rutas personales,
# claves con forma conocida y los textos del archivo local .patrones_privados (uno por línea;
# ese archivo no se sube nunca). Las líneas muy largas (imágenes en base64 de los cuadernos) se
# ignoran para evitar falsos positivos.

set -u
cd "$(dirname "$0")/.." || exit 1

if [ "${1:-}" = "--staged" ]; then
    LISTA=$(git diff --cached --name-only --diff-filter=ACMR)
elif git rev-parse --is-inside-work-tree >/dev/null 2>&1 && [ -n "$(git ls-files)" ]; then
    LISTA=$( (git ls-files; git ls-files --others --exclude-standard) | sort -u)
else
    LISTA=$(find . -type f ! -path "./.git/*" ! -path "./.cache/*" ! -path "*/__pycache__/*" \
            ! -path "./.pytest_cache/*" ! -name ".patrones_privados" | sed 's|^\./||')
fi

REGISTRO="${TMPDIR:-/tmp}/seguridad_$$"
rm -f "$REGISTRO"

RUTAS='[A-Za-z]:\\+Users\\+|/Users/[A-Za-z]|/home/[a-z]|/content/drive|My Drive|Mi unidad|OneDrive'
CLAVES='ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{35}|xox[abprs]-[A-Za-z0-9-]{10,}|sk-[A-Za-z0-9]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----'

PATRONES=""
if [ -f .patrones_privados ]; then
    PATRONES=$(tr -d '\r' < .patrones_privados | grep -v '^[[:space:]]*$' || true)
fi

echo "Comprobando seguridad..."
echo "$LISTA" | while IFS= read -r f; do
    [ -n "$f" ] && [ -f "$f" ] || continue
    case "$f" in
        scripts/comprobar_seguridad.sh) continue ;;
    esac
    case "$f" in
        *.xlsx|*.xls|*.xlsm|*.docx|*.doc|*.pptx|*.pdf|*.env|.env*|*.pem|*.key|*.p12|*.pfx|.patrones_privados)
            echo "  ✖ tipo de archivo no permitido: $f"; echo x >> "$REGISTRO" ;;
    esac
    TAM=$(wc -c < "$f" | tr -d ' ')
    if [ "$TAM" -gt 5242880 ]; then
        echo "  ✖ archivo de más de 5 MB: $f"; echo x >> "$REGISTRO"
    fi
    case "$f" in
        *.png|*.jpg|*.jpeg|*.gif|*.ico) continue ;;
    esac
    TEXTO=$(awk 'length($0) < 2000' "$f" 2>/dev/null | tr -d '\r')
    if printf '%s\n' "$TEXTO" | grep -nE "$RUTAS" >/dev/null 2>&1; then
        echo "  ✖ ruta personal en $f:"; printf '%s\n' "$TEXTO" | grep -nE "$RUTAS" | head -3 | cut -c1-160
        echo x >> "$REGISTRO"
    fi
    if printf '%s\n' "$TEXTO" | grep -nF '{{AUTOR}}' >/dev/null 2>&1; then
        echo "  ✖ falta sustituir {{AUTOR}} por el usuario de GitHub en $f"; echo x >> "$REGISTRO"
    fi
    if printf '%s\n' "$TEXTO" | grep -nE "$CLAVES" >/dev/null 2>&1; then
        echo "  ✖ posible clave o token en $f"; echo x >> "$REGISTRO"
    fi
    if [ -n "$PATRONES" ]; then
        printf '%s\n' "$PATRONES" | while IFS= read -r p; do
            if printf '%s\n' "$TEXTO" | grep -niF -- "$p" >/dev/null 2>&1; then
                echo "  ✖ texto privado (.patrones_privados) en $f"; echo x >> "$REGISTRO"
            fi
        done
    fi
done

if [ -f "$REGISTRO" ]; then
    N=$(wc -l < "$REGISTRO" | tr -d ' ')
    rm -f "$REGISTRO"
    echo "Se han encontrado $N problemas. Deben corregirse antes de publicar."
    exit 1
fi
echo "  ✔ Sin problemas."
exit 0
