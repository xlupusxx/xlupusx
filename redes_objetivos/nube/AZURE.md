# Entrenar la escala grande en Azure

Costo aproximado: una A100 (`Standard_NC24ads_A100_v4`) cuesta unos US$3.7 por hora y el trabajo
completo debería tardar de 3 a 5 horas, así que serían unos US$11–18, más unos centavos de disco.
Revisa el precio en tu región antes de crearla.

## 1. Pedir cuota de GPU (hazlo primero, puede tardar)

Las cuentas nuevas empiezan con 0 de cuota de GPU, y las de prueba gratuita no pueden tenerla: la
suscripción tiene que ser de pago por uso.

1. En [portal.azure.com](https://portal.azure.com) busca **Cuotas** (*Quotas*) y entra a **Proceso** (*Compute*).
2. Filtra por una región con A100, por ejemplo **East US**, **East US 2** o **South Central US**.
3. Busca **Standard NCADS_A100_v4 Family vCPUs** y pide **24**.

Si la rechazan o tarda, se puede pedir en otra región o pedir **Standard NCADS_A10_v4 Family vCPUs**
(GPU A10, más barata y más lenta) y usar `Standard_NV36ads_A10_v5`.

## 2. Crear la máquina

**Máquinas virtuales** → **Crear**:

* Región: la misma de la cuota.
* Imagen: **Ubuntu Server 22.04 LTS – x64 Gen2**.
* Tamaño: **Standard_NC24ads_A100_v4**.
* Autenticación: clave SSH (Azure te deja descargarla) o contraseña. Usuario: `azureuser`.
* Puertos de entrada: **SSH (22)**.
* Pestaña **Discos**: sube el disco del sistema operativo a **128 GB** (los datos del cerebro pesan ~12 GB).
* Pestaña **Administración**: activa el **apagado automático** a una hora segura, para que no se quede
  cobrando si se te olvida.

## 3. Arrancar el trabajo

Desde la Terminal de tu Mac (cambia la IP por la de tu máquina):

```bash
ssh azureuser@IP
curl -sL https://raw.githubusercontent.com/xlupusxx/xlupusx/claude/project-thread-5jhxqy/redes_objetivos/nube/azure.sh | bash
```

La primera vez instala el controlador de NVIDIA y **reinicia** la máquina: espera un par de minutos,
vuelve a entrar con `ssh` y corre el mismo `curl`. La segunda vez ya arranca el entrenamiento. Puedes
cerrar la Terminal: el trabajo sigue. Para ver cómo va:

```bash
ssh azureuser@IP
tail -f ~/redes.log
```

## 4. Bajar los resultados y apagar

Cuando el log diga `LISTO`:

```bash
scp azureuser@IP:~/resultados_grande.tar.gz ~/Documents/Lupus/
```

Y luego, en el portal, **Detener** la máquina (o **Eliminarla** con su grupo de recursos si ya no la vas
a usar). Apagarla desde dentro de Linux no basta: Azure sigue cobrando hasta que aparece como
*Detenida (desasignada)*.
