# 🔧 SETUP DVFS - Configuración del Control de Frecuencias Jetson

## Problema
El script PID no puede cambiar las frecuencias de CPU/GPU porque:
1. **Gobernador DVFS bloqueado**: El gobernador por defecto (ej. `powersave`, `schedutil`) no permite escritura manual
2. **Permisos insuficientes**: Los nodos `/sys` requieren permisos de escritura

## Solución rápida (2 pasos)

### Paso 1: Verificar estado actual
```bash
bash check_dvfs.sh
```
Esto mostrará los gobernadores actuales y gobernadores disponibles.

### Paso 2: Configurar gobernadores y permisos
```bash
# Opción A: Con sudo (una sola vez)
sudo bash setup_dvfs.sh
sudo bash setup_permisos.sh

# Opción B: Manualmente
# CPU a userspace
echo userspace | sudo tee /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor

# Dar permisos
sudo chmod 666 /sys/devices/system/cpu/cpu0/cpufreq/scaling_{min,max}_freq
```

### Paso 3: Ejecutar el script PID
```bash
python3 jetson_pid_dfs.py
```

## Detalles técnicos

### Gobernadores CPU disponibles en Jetson
- `powersave`: Minimiza consumo (por defecto) - **NO permite control manual**
- `performance`: Máxima velocidad - **NO permite control manual**
- `userspace`: **REQUERIDO** para control manual ✅
- `schedutil`: Dinámico (puede no permitir control manual)

### Gobernadores GPU disponibles
- `simple_ondemand`: Cambio dinámico (por defecto)
- `userspace`: Necesario para control manual ✅
- `performance`: Máxima velocidad

### Nodos /sys requeridos

**CPU:**
```
/sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq
/sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq
/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor
```

**GPU:**
```
/sys/devices/platform/17000000.gv11b/devfreq/17000000.gv11b/min_freq
/sys/devices/platform/17000000.gv11b/devfreq/17000000.gv11b/max_freq
/sys/devices/platform/17000000.gv11b/devfreq/17000000.gv11b/governor
```

**EMC:**
```
/sys/kernel/debug/bpmp/debug/clk/emc/rate
```

## Solución de problemas

### ❌ "Permission denied" al ejecutar
```bash
# Opción 1: Ejecutar con sudo
sudo python3 jetson_pid_dfs.py

# Opción 2: Dar permisos y ejecutar sin sudo
sudo bash setup_permisos.sh
python3 jetson_pid_dfs.py
```

### ❌ "No such file or directory" para GPU
Tu Jetson podría tener diferente path. Verifica:
```bash
find /sys/devices/platform -name "*gv11b*" -type d
find /sys/devices/platform -name "*gpu*" -type d
```

### ❌ El script se cierra con error 134 (SIGABRT)
Indica error crítico, probablemente al intentar escribir sin permisos:
1. Ejecuta `bash check_dvfs.sh` para diagnóstico
2. Ejecuta `sudo bash setup_dvfs.sh && sudo bash setup_permisos.sh`
3. Intenta nuevamente

## Reversión a gobernador por defecto
```bash
# CPU
echo powersave | sudo tee /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor

# GPU
echo simple_ondemand | sudo tee /sys/devices/platform/17000000.gv11b/devfreq/17000000.gv11b/governor
```

## Archivos helper
- `check_dvfs.sh` - Diagnóstico del estado DVFS
- `setup_dvfs.sh` - Configura gobernadores a userspace
- `setup_permisos.sh` - Configura permisos /sys

Ejecuta antes de `jetson_pid_dfs.py`:
```bash
sudo bash setup_dvfs.sh && sudo bash setup_permisos.sh
python3 jetson_pid_dfs.py
```
