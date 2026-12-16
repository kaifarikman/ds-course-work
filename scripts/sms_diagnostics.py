"""Run five validation folds for each SMS mode without updating primary results."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from common import RESULTS, ROOT
from train_sms import run

modes = {'base':'Исходные SMS','real':'Добавлены реальные SMS',
         'synthetic':'Добавлены сгенерированные SMS','combined':'Добавлены оба источника'}

def collect():
    frames = []
    for mode in modes:
        for i in range(1,6):
            split = f'fold{i}'
            run(split, mode, False, diagnostics=True)
            data = pd.read_csv(ROOT/'runs'/'sms_diagnostics'/split/mode/'curve.csv')
            frames.append(data.assign(mode=mode,fold=i))
    return pd.concat(frames,ignore_index=True)

def plot(df, folder):
    for batch in (False,True):
        fig, axes = plt.subplots(2,2,figsize=(11,6.8),sharex=True,sharey=True,layout='constrained')
        for ax,(mode,title) in zip(axes.flat,modes.items()):
            d=df[df['mode']==mode]
            if batch:
                f=d[d.fold==1].set_index('step').batch_loss.iloc[1:]
                ax.plot(f,color='#7599ac',lw=1,label='Отдельный батч')
                ax.plot(f.rolling(10).mean(),color='#a84116',lw=2,label='Среднее за 10 шагов')
            else:
                g=d.groupby('step')
                ax.plot(g.train_loss.mean(),color='#175477',label='Обучение')
                ax.plot(g.val_loss.mean(),color='#ad451e',label='Валидация')
                low,high=g.val_loss.min(),g.val_loss.max()
                ax.fill_between(low.index,low,high,color='#ad451e',alpha=.14,label='Размах по фолдам')
            ax.set_title(title)
            ax.grid(alpha=.15)
        axes[0,0].legend(fontsize=8)
        fig.supxlabel('Шаг оптимизатора')
        fig.supylabel('Log loss')
        fig.suptitle('Потери до обновления весов · первый фолд со второго шага' if batch else
                     'Средние потери после обновления весов · пять фолдов',fontsize=15)
        fig.savefig(folder/('batches.png' if batch else 'validation.png'),dpi=160)
        plt.close(fig)

if __name__=='__main__':
    folder=RESULTS/'sms_diagnostics'
    folder.mkdir(exist_ok=True)
    data=collect()
    data.to_csv(folder/'steps.csv',index=False)
    plot(data,folder)
