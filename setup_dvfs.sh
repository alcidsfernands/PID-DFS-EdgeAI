#!/bin/bash
# Script para configurar gobernadores DVFS a userspace (necesario para control manual)

echo "🔧 Configurando gobernadores DVFS a modo userspace..."
echo ""

# CPU a userspace
echo "⚙️  Configurando CPU a userspace..."
echo userspace | sudo tee /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor > /dev/null
echo "✅ CPU gobernador: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"
echo ""

# GPU a userspace (si está disponible)
GPU_GOVERNOR_PATH="/sys/devices/platform/17000000.gv11b/devfreq/17000000.gv11b/governor"
if [ -f "$GPU_GOVERNOR_PATH" ]; then
    echo "⚙️  Configurando GPU a userspace..."
    AVAILABLE=$(cat /sys/devices/platform/17000000.gv11b/devfreq/17000000.gv11b/available_governors 2>/dev/null)
    if echo "$AVAILABLE" | grep -q "userspace"; then
        echo userspace | sudo tee "$GPU_GOVERNOR_PATH" > /dev/null
        echo "✅ GPU gobernador: $(cat $GPU_GOVERNOR_PATH)"
    else
        echo "⚠️  userspace no disponible para GPU. Gobernadores disponibles: $AVAILABLE"
        # Seleccionar el primer gobernador disponible para permitir control manual
        FIRST_GOV=$(echo $AVAILABLE | awk '{print $1}')
        echo "   Usando: $FIRST_GOV"
        echo "$FIRST_GOV" | sudo tee "$GPU_GOVERNOR_PATH" > /dev/null
    fi
else
    echo "⚠️  No se encontró gobernador GPU (puede estar usando devfreq con control diferente)"
fi
echo ""

echo "✅ Configuración DVFS completada"
echo ""
echo "Para verificar, ejecuta: bash check_dvfs.sh"
