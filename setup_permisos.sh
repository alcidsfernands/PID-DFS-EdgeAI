#!/bin/bash
# Script para configurar permisos de sysfs sin necesidad de sudo para el script PID

echo "🔧 Configurando permisos /sys para control DVFS..."
echo ""

# CPU permisos
echo "⚙️  Configurando permisos CPU..."
sudo chmod 666 /sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq
sudo chmod 666 /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq
sudo chmod 666 /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor
echo "✅ Permisos CPU configurados"
echo ""

# GPU permisos
echo "⚙️  Configurando permisos GPU..."
GPU_PATH="/sys/devices/platform/17000000.gv11b/devfreq/17000000.gv11b"
if [ -d "$GPU_PATH" ]; then
    sudo chmod 666 "$GPU_PATH/min_freq" 2>/dev/null || true
    sudo chmod 666 "$GPU_PATH/max_freq" 2>/dev/null || true
    sudo chmod 666 "$GPU_PATH/governor" 2>/dev/null || true
    echo "✅ Permisos GPU configurados"
else
    echo "⚠️  GPU path no encontrada, verificando alternativas..."
    # Buscar GPU devfreq alternativos
    for path in /sys/devices/platform/*/devfreq/*/min_freq; do
        if [ -f "$path" ]; then
            echo "   Encontrado: $(dirname $path)"
            sudo chmod 666 "$path" 2>/dev/null || true
            sudo chmod 666 "$(dirname $path)/max_freq" 2>/dev/null || true
        fi
    done
fi
echo ""

# EMC permisos - debug filesystem (necesita mount remount)
echo "⚙️  Configurando permisos EMC (debug filesystem)..."
EMC_RATE="/sys/kernel/debug/bpmp/debug/clk/emc/rate"
if [ -f "$EMC_RATE" ]; then
    # Primero intentar chmod directo (puede funcionar si debug FS está en modo rw)
    if sudo chmod 666 "$EMC_RATE" 2>/dev/null; then
        echo "✅ Permisos EMC configurados (chmod directo)"
    else
        echo "⚠️  chmod directo falló, intentando mount remount..."
        # Remount debugfs con modo rw (puede permitir acceso)
        if sudo mount -o remount,mode=755 /sys/kernel/debug 2>/dev/null; then
            sudo chmod 666 "$EMC_RATE" 2>/dev/null || true
            echo "✅ Permisos EMC configurados (mount remount)"
        else
            echo "⚠️  No se pudo configurar EMC. Ejecuta con sudo si necesitas control EMC:"
            echo "     sudo python3 jetson_pid_dfs.py"
        fi
    fi
else
    echo "⚠️  EMC no accesible en path esperado"
fi
echo ""

# Verificar
echo "✅ Permisos completados. Ahora puedes ejecutar sin sudo:"
echo "   python3 jetson_pid_dfs.py"
echo ""
echo "💡 Si aún hay errores de permiso en EMC, ejecuta con sudo:"
echo "   sudo python3 jetson_pid_dfs.py"
