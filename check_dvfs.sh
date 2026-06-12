#!/bin/bash
# Script para verificar y configurar el gobernador DVFS en Jetson

echo "=== DIAGNOSTICO DE GOBERNADORES DVFS ==="
echo ""

# CPU Governor
echo "🔍 CPU Governor actual:"
cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor
echo ""

echo "📋 Gobernadores CPU disponibles:"
cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_available_governors
echo ""

# GPU Governor
echo "🔍 GPU Governor actual:"
if [ -f /sys/devices/platform/17000000.gv11b/devfreq/17000000.gv11b/governor ]; then
    cat /sys/devices/platform/17000000.gv11b/devfreq/17000000.gv11b/governor
else
    echo "⚠️  No se encontró el archivo de gobernador GPU"
fi
echo ""

echo "📋 Gobernadores GPU disponibles:"
if [ -f /sys/devices/platform/17000000.gv11b/devfreq/17000000.gv11b/available_governors ]; then
    cat /sys/devices/platform/17000000.gv11b/devfreq/17000000.gv11b/available_governors
else
    echo "⚠️  No se encontró la lista de gobernadores GPU"
fi
echo ""

# EMC Governor
echo "🔍 EMC Governor actual:"
if [ -f /sys/kernel/debug/bpmp/debug/clk/emc/rate ]; then
    echo "EMC es de escritura directa (no usa gobernador)"
else
    echo "⚠️  No se encontró acceso a EMC"
fi
echo ""

echo "=== SOLUCION RECOMENDADA ==="
echo ""
echo "Para cambiar frecuencias manualmente, ejecuta como root:"
echo ""
echo "  # CPU a userspace"
echo "  echo userspace | sudo tee /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"
echo ""
echo "  # GPU si usa devfreq_governor"
echo "  echo userspace | sudo tee /sys/devices/platform/17000000.gv11b/devfreq/17000000.gv11b/governor"
echo ""
echo "O ejecuta el script setup_dvfs.sh incluido"
