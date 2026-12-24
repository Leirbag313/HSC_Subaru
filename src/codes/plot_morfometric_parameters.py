import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from astropy.io import fits

# Nome do arquivo FITS
filename = "Downloads/mfmtk-HSC-DESI-DR1.fits"

# Filtros ópticos
filtros = ['g', 'r', 'i', 'z', 'y', 'nb816']

# Colunas base para cada filtro
prefixos = [
    'nFit2D_', 'C1_', 'A3_', 'S3_', 'G_',
    'H_', 'M20_', 'psi_', 'sigma_psi_'
]

# Abrir arquivo FITS e extrair dados
with fits.open(filename) as hdul:
    data = hdul[1].data  # Assumindo que os dados estão na extensão 1

# Extrair flags jc_1 e merg_1 convertidos corretamente
jc_1 = data['jc_1']
merg_1 = data['merg_1']

# Para cada filtro, criar um DataFrame com as colunas desejadas
for filtro in filtros:
    colunas_filtro = [prefixo + filtro for prefixo in prefixos]
    
    # Criar DataFrame para o filtro atual
    df_filtro = pd.DataFrame({
    	col: data[col].byteswap().view(data[col].dtype.newbyteorder('<')) for col in colunas_filtro
	})


    # Adicione a coluna de cor por grupo
    df_filtro['grupo'] = [
    	'jc' if jc != 'Non-Stripping' else
    	'merg' if merg == 'Merger' else
    	'outro'
    	for jc, merg in zip(jc_1, merg_1)
	]

    # Escolha uma paleta personalizada
    paleta = {
    	'jc': 'red',
    	'merg': 'blue',
    	'outro': 'gray'
	}
	
    # Criar PairGrid com hue e palette
    g = sns.PairGrid(df_filtro, vars=colunas_filtro, hue='grupo', palette=paleta)
    g.map_upper(sns.scatterplot, s=10)
    g.map_lower(sns.kdeplot, cmap="Blues_d")
    g.map_diag(sns.histplot, multiple='stack')
    g.add_legend(title="Classificação")
    plt.suptitle(f"Matriz de Dispersão - Filtro {filtro}", y=1.02)
    plt.tight_layout()
    plt.show()


