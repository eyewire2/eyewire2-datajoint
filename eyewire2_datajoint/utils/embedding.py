import numpy as np
import seaborn as sns
from matplotlib import pyplot as plt, patheffects
from adjustText import adjust_text


def plot_embedding(data, labels, use_label=None, label2name=None,
                   figsize=(8, 8), palette='tab20', annotate=True):
    data = np.asarray(data)
    labels = np.asarray(labels)
    if use_label is None:
        use_label = np.ones(data.shape[0], dtype=bool)
    else:
        use_label = np.asarray(use_label)

    label_order = np.sort(np.unique(labels[use_label & np.array([l is not None for l in labels])]))

    fig, ax = plt.subplots(1, 1, figsize=figsize)
    sns.despine()

    sns.scatterplot(x=data[~use_label, 0],
                    y=data[~use_label, 1],
                    ax=ax, alpha=1, color='lightgray', edgecolor='none', legend=False, marker='o')

    rand_order = np.random.permutation(np.where(use_label)[0])
    sns.scatterplot(x=data[rand_order, 0],
                    y=data[rand_order, 1],
                    hue=labels[rand_order],
                    hue_order=label_order,
                    style=labels[rand_order],
                    style_order=np.random.permutation(label_order),
                    ax=ax, alpha=1,
                    palette=palette,
                    edgecolor='k')

    ax.set(
        xlabel='dim0', ylabel='dim1',
        title=f'n-labeled={np.sum(use_label)}={np.mean(use_label):.0%}\nn-unlabeled={np.sum(~use_label)}')

    if annotate:
        texts = []
        for i, label in enumerate(label_order):
            is_ct = labels == label
            emb_ct = data[is_ct]
            ct_mean = np.mean(emb_ct, axis=0)
            ct_dists = np.sum((emb_ct - ct_mean) ** 2, axis=1) ** 0.5
            pos_text = emb_ct[np.argmin(ct_dists)]

            if label2name is not None:
                txt = label2name.get(label, str(label))
            else:
                txt = str(label)

            text = ax.text(
                *pos_text, txt,
                ha='center', va='center', c='k', fontsize=12,
                path_effects=[patheffects.withStroke(linewidth=3, foreground="w")]
            )
            texts.append(text)

        adjust_text(texts, arrowprops=dict(arrowstyle='-', color='k'))

    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize='small', ncols=2)
    ax.axis('equal')
    return fig, ax
