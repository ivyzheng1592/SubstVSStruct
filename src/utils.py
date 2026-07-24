"""Plot accuracy, attention, and embedding inspection results."""
from typing import Any, Dict, List, Mapping, Sequence

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from nooverlap import push_text_free
from sklearn.decomposition import PCA

import hyper_params as hp


EMBED_NEW_IDX = [
    "m", "n", "ŋ", "p", "t", "k", "b", "d", "g", "f", "s", "θ", "ʃ", "v",
    "z", "ð", "ʒ", "h", "i", "e", "u", "o", "ɪ", "ɛ", "ʊ", "ɔ",
]

COLOR_PALETTE = [
    "rgb(138, 29, 99)", "rgb(107, 24, 93)", "rgb(76, 21, 80)",
    "rgb(250, 205, 145)", "rgb(246, 173, 119)", "rgb(240, 142, 98)",
    "rgb(216, 80, 83)", "rgb(195, 56, 90)", "rgb(168, 40, 96)",
    "rgb(18, 78, 43)", "rgb(34, 120, 36)", "rgb(115, 152, 5)",
    "rgb(195, 182, 59)", "rgb(140, 193, 186)", "rgb(60, 154, 171)",
    "rgb(30, 110, 161)", "rgb(38, 62, 144)", "rgb(239, 226, 156)",
    "rgb(158,1,66)", "rgb(213,62,79)", "rgb(94,79,162)", "rgb(50,136,189)",
    "rgb(244,109,67)", "rgb(253,174,97)", "rgb(102,194,165)",
    "rgb(171,221,164)",
]

FOCUS_COLOR_PALETTE = [
    "rgb(158,1,66)", "rgb(213,62,79)", "rgb(94,79,162)", "rgb(50,136,189)",
    "rgb(244,109,67)", "rgb(253,174,97)", "rgb(102,194,165)",
    "rgb(171,221,164)",
]


def _rgb_to_hex(color: str) -> str:
    """Convert one RGB string to a hexadecimal color string."""
    channels = color.removeprefix("rgb(").removesuffix(")").split(",")
    return "#{:02x}{:02x}{:02x}".format(*(int(channel.strip()) for channel in channels))


def _build_color_map(labels: Sequence[Any], palette: Sequence[str]) -> Dict[Any, str]:
    """Map labels to colors from one palette."""
    return {label: palette[i % len(palette)] for i, label in enumerate(labels)}


def _build_legend_handles(
    labels: Sequence[str],
    colors: Mapping[str, str],
    marker_size: float,
) -> List[Line2D]:
    """Build legend handles for embedding plots."""
    return [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            markerfacecolor=colors[label],
            markeredgecolor=colors[label],
            markersize=marker_size,
            alpha=1.0,
            label=label,
        )
        for label in labels
    ]


def save_to_file(data_store, save_file):
    """Save one dictionary store as a CSV file."""
    pd.DataFrame(data_store).to_csv(save_file, index=False)


def plot_acc(acc_store, acc_plot):
    """Plot reconstruction loss, prediction loss, and prediction accuracy."""
    acc_data = pd.DataFrame(acc_store)
    train_data = acc_data[acc_data["record_type"] == "train"]
    valid_data = acc_data[acc_data["record_type"] == "valid"]
    test_data = acc_data[acc_data["record_type"] == "test"]

    figure, (axis1, axis2, axis3) = plt.subplots(3, 1, sharex=True, figsize=(6, 8))
    axis1.plot(train_data["epoch"], train_data["rec_loss"], label="train")
    axis1.plot(valid_data["epoch"], valid_data["rec_loss"], label="valid")
    axis1.plot(test_data["epoch"], test_data["rec_loss"], label="test")
    axis1.legend()
    axis1.set_title("Reconstruction Loss")
    axis1.set_ylim(-0.5, 20.5)

    axis2.plot(train_data["epoch"], train_data["pred_loss"], label="train")
    axis2.plot(valid_data["epoch"], valid_data["pred_loss"], label="valid")
    axis2.plot(test_data["epoch"], test_data["pred_loss"], label="test")
    axis2.legend()
    axis2.set_title("Prediction Loss")
    axis2.set_ylim(-0.1, 3.1)

    axis3.plot(train_data["epoch"], train_data["pred_acc"], label="train")
    axis3.plot(valid_data["epoch"], valid_data["pred_acc"], label="valid")
    axis3.plot(test_data["epoch"], test_data["pred_acc"], label="test")
    axis3.legend()
    axis3.set_title("Prediction Accuracy")
    axis3.set_ylim(-0.05, 1.05)

    plt.savefig(acc_plot)
    plt.close()


def plot_att(
    ur_aud,
    sr_txt,
    sr_aud,
    txt_attention,
    aud_attention,
    txt_att_plot,
    aud_att_plot,
):
    """Plot text and audio attention for one example."""
    ur_aud = ur_aud.detach().cpu().numpy()
    sr_aud = sr_aud.detach().cpu().numpy()
    txt_attention = txt_attention.detach().cpu().numpy()
    aud_attention = aud_attention.detach().cpu().numpy()

    fig, (axis1, axis2) = plt.subplots(2, 1, sharex=True, figsize=(6, 6))
    axis1.imshow(ur_aud, origin="lower", aspect="auto")
    axis2.imshow(txt_attention, origin="lower", aspect="auto", cmap="bone")
    axis2.set_yticks(np.arange(len(sr_txt)), sr_txt)
    plt.tight_layout()
    plt.savefig(txt_att_plot, dpi=300)
    plt.close()

    fig, axes = plt.subplots(2, 2, figsize=(12, 6))
    axes[0, 0].axis("off")
    axes[0, 1].imshow(ur_aud, origin="lower", aspect="auto")
    axes[1, 0].imshow(sr_aud, origin="lower", aspect="auto")
    axes[1, 1].imshow(aud_attention, origin="lower", aspect="auto", cmap="bone")
    plt.tight_layout()
    plt.savefig(aud_att_plot, dpi=300)
    plt.close()


def plot_embed(embed_store, focus_list, embed_plot, plot_option="focus"):
    """Plot one static 3D embedding snapshot."""
    embed_df = pd.DataFrame.from_dict(embed_store, orient="index")
    focus_embed_df = embed_df[embed_df.index.isin(focus_list)].reindex(hp.vowels)
    focus_embed_df = focus_embed_df.dropna(how="all")
    all_embed_df = embed_df.reindex(EMBED_NEW_IDX).dropna(how="all")

    focus_pca = PCA(n_components=3)
    focus_reduced_data = focus_pca.fit_transform(focus_embed_df)
    focus_reduced_df = pd.DataFrame(focus_reduced_data, columns=["pc1", "pc2", "pc3"])
    focus_reduced_df["phoneme"] = focus_embed_df.index
    focus_embed_colors = {
        phoneme: _rgb_to_hex(color)
        for phoneme, color in _build_color_map(
            hp.vowels,
            FOCUS_COLOR_PALETTE,
        ).items()
    }

    plt.rcParams.update({"font.size": 5})
    if plot_option == "all":
        all_pca = PCA(n_components=3)
        all_reduced_data = all_pca.fit_transform(all_embed_df)
        all_reduced_df = pd.DataFrame(all_reduced_data, columns=["pc1", "pc2", "pc3"])
        all_reduced_df["phoneme"] = all_embed_df.index
        all_embed_colors = {
            phoneme: _rgb_to_hex(color)
            for phoneme, color in _build_color_map(
                EMBED_NEW_IDX,
                COLOR_PALETTE,
            ).items()
        }

        fig = plt.figure(figsize=(6, 2.5))
        focus_ax = fig.add_subplot(121, projection="3d")
        all_ax = fig.add_subplot(122, projection="3d")
        focus_ax.set_position([0.00, 0.15, 0.35, 0.75])
        all_ax.set_position([0.35, 0.15, 0.35, 0.75])
        for i in focus_reduced_df.index:
            label = focus_reduced_df.loc[i, "phoneme"]
            focus_ax.scatter(
                focus_reduced_df.loc[i, "pc1"],
                focus_reduced_df.loc[i, "pc2"],
                focus_reduced_df.loc[i, "pc3"],
                s=5,
                color=focus_embed_colors[label],
                label=label,
            )
            focus_ax.text(
                focus_reduced_df.loc[i, "pc1"],
                focus_reduced_df.loc[i, "pc2"],
                focus_reduced_df.loc[i, "pc3"],
                label,
                ha="left",
                va="bottom",
            )
        focus_ax.set_title("Vowel embedding")
        focus_ax.set_xlabel("pc1")
        focus_ax.set_ylabel("pc2")
        focus_ax.set_zlabel("pc3")
        push_text_free(fig, focus_ax)

        for i in all_reduced_df.index:
            label = all_reduced_df.loc[i, "phoneme"]
            all_ax.scatter(
                all_reduced_df.loc[i, "pc1"],
                all_reduced_df.loc[i, "pc2"],
                all_reduced_df.loc[i, "pc3"],
                s=5,
                color=all_embed_colors[label],
                label=label,
            )
            all_ax.text(
                all_reduced_df.loc[i, "pc1"],
                all_reduced_df.loc[i, "pc2"],
                all_reduced_df.loc[i, "pc3"],
                label,
                ha="left",
                va="bottom",
            )
        all_ax.set_title("Phoneme embedding")
        all_ax.set_xlabel("pc1")
        all_ax.set_ylabel("pc2")
        all_ax.set_zlabel("pc3")
        push_text_free(fig, all_ax)
        fig.legend(
            handles=_build_legend_handles(EMBED_NEW_IDX, all_embed_colors, 3),
            loc="center left",
            bbox_to_anchor=(0.78, 0.5),
            ncol=2,
            frameon=False,
            fontsize=5,
            handletextpad=0.2,
            columnspacing=0.5,
        )
    else:
        fig = plt.figure(figsize=(2.5, 2))
        ax = fig.add_subplot(111, projection="3d")
        ax.set_position([0.0, 0.25, 0.7, 0.7])
        for i in focus_reduced_df.index:
            label = focus_reduced_df.loc[i, "phoneme"]
            ax.scatter(
                focus_reduced_df.loc[i, "pc1"],
                focus_reduced_df.loc[i, "pc2"],
                focus_reduced_df.loc[i, "pc3"],
                s=5,
                color=focus_embed_colors[label],
                label=label,
            )
            ax.text(
                focus_reduced_df.loc[i, "pc1"],
                focus_reduced_df.loc[i, "pc2"],
                focus_reduced_df.loc[i, "pc3"],
                label,
                ha="left",
                va="bottom",
            )
        ax.set_xlabel("pc1")
        ax.set_ylabel("pc2")
        ax.set_zlabel("pc3")
        fig.legend(
            handles=_build_legend_handles(hp.vowels, focus_embed_colors, 3),
            loc="center left",
            bbox_to_anchor=(0.85, 0.6),
            ncol=1,
            frameon=False,
            fontsize=5,
            handletextpad=0.2,
            columnspacing=0.5,
        )
        push_text_free(fig, ax)
    plt.savefig(embed_plot, dpi=300)
    plt.close()


def plot_embed_updated(embed_store, focus_list, embed_plot):
    """Plot animated 3D embedding trajectories across epochs."""
    dfs = []
    for key, value in embed_store.items():
        df = pd.DataFrame.from_dict(value, orient="index")
        df["phoneme"] = df.index
        df["file_name"] = key
        dfs.append(df)
    combined_df = pd.concat(dfs, ignore_index=True)

    metadata = combined_df["file_name"].str.extract(
        r"^(?P<condition>.+)_run(?P<run_num>\d+)_epoch(?P<epoch>-?\d+)_seq2seq\.pth$"
    )
    required_columns = ["condition", "run_num", "epoch"]
    if metadata[required_columns].isnull().any().any():
        bad_files = combined_df.loc[
            metadata[required_columns].isnull().any(axis=1), "file_name"
        ].tolist()
        raise RuntimeError(f"Could not parse embedding metadata from file names: {bad_files}")
    metadata["run_num"] = metadata["run_num"].astype(int)
    metadata["epoch"] = metadata["epoch"].astype(int)
    combined_df = pd.concat([combined_df, metadata], axis=1)
    focus_combined_df = combined_df[
        combined_df["phoneme"].isin(focus_list)
    ].reset_index()

    pca = PCA(n_components=3)
    reduced_data = pca.fit_transform(combined_df.loc[:, 0:10])
    reduced_df = pd.DataFrame(reduced_data, columns=["pc1", "pc2", "pc3"])
    focus_pca = PCA(n_components=3)
    focus_reduced_data = focus_pca.fit_transform(focus_combined_df.loc[:, 0:10])
    focus_reduced_df = pd.DataFrame(
        focus_reduced_data,
        columns=["pc1", "pc2", "pc3"],
    )
    combined_df = pd.concat([combined_df, reduced_df], axis=1)
    focus_combined_df = pd.concat([focus_combined_df, focus_reduced_df], axis=1)

    phoneme = pd.CategoricalDtype(categories=EMBED_NEW_IDX, ordered=True)
    vowel = pd.CategoricalDtype(categories=hp.vowels, ordered=True)
    combined_df["phoneme"] = combined_df["phoneme"].astype(phoneme)
    focus_combined_df["phoneme"] = focus_combined_df["phoneme"].astype(vowel)
    combined_df = combined_df.sort_values(["phoneme", "epoch"])
    focus_combined_df = focus_combined_df.sort_values(["phoneme", "epoch"])

    phoneme_colors = _build_color_map(EMBED_NEW_IDX, COLOR_PALETTE)
    vowel_colors = _build_color_map(hp.vowels, FOCUS_COLOR_PALETTE)
    epochs = sorted(combined_df["epoch"].unique())

    def build_trace(plot_df, label, color, visible=None, showlegend=None):
        trace_kwargs = {
            "x": plot_df["pc1"], "y": plot_df["pc2"], "z": plot_df["pc3"],
            "mode": "markers", "name": label, "legendgroup": label,
            "marker": {"size": 4, "color": color},
            "text": plot_df["phoneme"].astype(str),
            "hovertemplate": "phoneme=%{text}<br>pc1=%{x}<br>pc2=%{y}<br>pc3=%{z}<extra></extra>",
        }
        if visible is not None:
            trace_kwargs["visible"] = visible
        if showlegend is not None:
            trace_kwargs["showlegend"] = showlegend
        return go.Scatter3d(**trace_kwargs)

    initial_epoch = epochs[0]
    traces = []
    for label in EMBED_NEW_IDX:
        plot_df = combined_df[
            (combined_df["epoch"] == initial_epoch)
            & (combined_df["phoneme"] == label)
        ]
        traces.append(
            build_trace(plot_df, label, phoneme_colors[label], True, True)
        )
    for label in hp.vowels:
        plot_df = focus_combined_df[
            (focus_combined_df["epoch"] == initial_epoch)
            & (focus_combined_df["phoneme"] == label)
        ]
        traces.append(
            build_trace(plot_df, label, vowel_colors[label], False, False)
        )

    phoneme_count = len(EMBED_NEW_IDX)
    vowel_count = len(hp.vowels)
    frames = []
    for epoch in epochs:
        frame_traces = []
        for label in EMBED_NEW_IDX:
            plot_df = combined_df[
                (combined_df["epoch"] == epoch)
                & (combined_df["phoneme"] == label)
            ]
            frame_traces.append(build_trace(plot_df, label, phoneme_colors[label]))
        for label in hp.vowels:
            plot_df = focus_combined_df[
                (focus_combined_df["epoch"] == epoch)
                & (focus_combined_df["phoneme"] == label)
            ]
            frame_traces.append(build_trace(plot_df, label, vowel_colors[label]))
        frames.append(
            go.Frame(
                name=str(epoch),
                data=frame_traces,
                traces=list(range(phoneme_count + vowel_count)),
            )
        )

    slider_steps = []
    for epoch in epochs:
        slider_steps.append(
            {
                "label": str(epoch),
                "method": "animate",
                "args": [
                    [str(epoch)],
                    {
                        "mode": "immediate",
                        "frame": {"duration": 0, "redraw": True},
                        "transition": {"duration": 0},
                    },
                ],
            }
        )
    visibility_phoneme = [True] * phoneme_count + [False] * vowel_count
    visibility_vowel = [False] * phoneme_count + [True] * vowel_count
    fig = go.Figure(data=traces, frames=frames)
    fig.update_layout(
        title="Phoneme embedding",
        scene={
            "xaxis_title": "pc1",
            "yaxis_title": "pc2",
            "zaxis_title": "pc3",
        },
        legend={"itemsizing": "constant"},
        updatemenus=[
            {
                "type": "buttons",
                "direction": "right",
                "x": 0,
                "y": 1.15,
                "buttons": [
                    {
                        "label": "phoneme",
                        "method": "update",
                        "args": [
                            {
                                "visible": visibility_phoneme,
                                "showlegend": visibility_phoneme,
                            },
                            {"title": "Phoneme embedding"},
                        ],
                    },
                    {
                        "label": "vowel",
                        "method": "update",
                        "args": [
                            {
                                "visible": visibility_vowel,
                                "showlegend": visibility_vowel,
                            },
                            {"title": "Vowel embedding"},
                        ],
                    },
                    {
                        "label": "play",
                        "method": "animate",
                        "args": [
                            None,
                            {
                                "fromcurrent": True,
                                "frame": {"duration": 500, "redraw": True},
                                "transition": {"duration": 0},
                            },
                        ],
                    },
                    {
                        "label": "pause",
                        "method": "animate",
                        "args": [
                            [None],
                            {
                                "mode": "immediate",
                                "frame": {"duration": 0, "redraw": False},
                                "transition": {"duration": 0},
                            },
                        ],
                    },
                ],
            }
        ],
        sliders=[
            {
                "active": 0,
                "currentvalue": {"prefix": "epoch="},
                "pad": {"t": 40},
                "steps": slider_steps,
            }
        ],
    )
    fig.write_html(embed_plot)


def _valid_audio_embeddings(aud_embed_store):
    """Remove audio embeddings without two valid vowel labels."""
    combined_df = pd.DataFrame(aud_embed_store)
    invalid_item_indices = combined_df.loc[
        combined_df["vowel_label"].isin([None, False]), "item_index"
    ].unique()
    return combined_df[~combined_df["item_index"].isin(invalid_item_indices)].copy()


def plot_aud_embed(aud_embed_store, embed_plot):
    """Plot one static 3D audio vowel embedding snapshot."""
    combined_df = _valid_audio_embeddings(aud_embed_store)
    if len(combined_df) == 0:
        return 0
    pred_df = combined_df[combined_df["spectrogram_type"] == "pred"].copy()
    if len(pred_df) == 0:
        return 0
    vowel_dtype = pd.CategoricalDtype(categories=hp.vowels, ordered=True)
    pred_df["vowel_label"] = pred_df["vowel_label"].astype(vowel_dtype)
    pred_df = pred_df.sort_values(["vowel_label", "word_ref", "vowel_index"])

    feature_cols = [col for col in combined_df.columns if col.startswith("mel_")]
    pca = PCA(n_components=3)
    reduced_data = pca.fit_transform(pred_df[feature_cols])
    reduced_df = pd.DataFrame(reduced_data, columns=["pc1", "pc2", "pc3"])
    reduced_df["word_ref"] = pred_df["word_ref"].to_numpy()
    reduced_df["vowel_index"] = pred_df["vowel_index"].to_numpy()
    reduced_df["vowel_label"] = pred_df["vowel_label"].to_numpy()

    colors = {
        label: _rgb_to_hex(color)
        for label, color in _build_color_map(hp.vowels, FOCUS_COLOR_PALETTE).items()
    }
    plt.rcParams.update({"font.size": 5})
    fig = plt.figure(figsize=(2.5, 2))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_position([0.0, 0.25, 0.7, 0.7])
    for vowel_label in hp.vowels:
        plot_df = reduced_df[reduced_df["vowel_label"] == vowel_label]
        if len(plot_df) == 0:
            continue
        ax.scatter(
            xs=plot_df["pc1"],
            ys=plot_df["pc2"],
            zs=plot_df["pc3"],
            s=0.1,
            color=colors[vowel_label],
            alpha=0.5,
            label=vowel_label,
        )
    ax.set_xlabel("pc1")
    ax.set_ylabel("pc2")
    ax.set_zlabel("pc3")
    fig.legend(
        handles=_build_legend_handles(hp.vowels, colors, marker_size=3),
        loc="center left",
        bbox_to_anchor=(0.85, 0.6),
        ncol=1,
        frameon=False,
        fontsize=5,
        handletextpad=0.2,
        columnspacing=0.5,
    )
    push_text_free(fig, ax)
    plt.savefig(embed_plot, dpi=300)
    plt.close()
    return int(pred_df["item_index"].nunique())


def plot_aud_embed_updated(aud_embed_store, embed_plot):
    """Plot interactive source, target, and predicted audio embeddings."""
    combined_df = _valid_audio_embeddings(aud_embed_store)
    spectrogram_types = ["source", "target", "pred"]
    if len(combined_df) == 0:
        return 0
    vowel_dtype = pd.CategoricalDtype(categories=hp.vowels, ordered=True)
    spectrogram_dtype = pd.CategoricalDtype(categories=spectrogram_types, ordered=True)
    combined_df["vowel_label"] = combined_df["vowel_label"].astype(vowel_dtype)
    combined_df["spectrogram_type"] = combined_df["spectrogram_type"].astype(spectrogram_dtype)
    combined_df = combined_df.sort_values(
        ["spectrogram_type", "vowel_label", "word_ref", "vowel_index"]
    )

    feature_cols = [col for col in combined_df.columns if col.startswith("mel_")]
    reduced_data = PCA(n_components=3).fit_transform(combined_df[feature_cols])
    reduced_df = pd.DataFrame(reduced_data, columns=["pc1", "pc2", "pc3"])
    for column in ("word_ref", "vowel_index", "vowel_label", "spectrogram_type"):
        reduced_df[column] = combined_df[column].to_numpy()

    plotted_vowels = [
        label for label in hp.vowels if label in set(reduced_df["vowel_label"])
    ]
    colors = {
        label: _rgb_to_hex(color)
        for label, color in _build_color_map(hp.vowels, FOCUS_COLOR_PALETTE).items()
    }
    fig = go.Figure()
    for spectrogram_type in spectrogram_types:
        spectrogram_df = reduced_df[
            reduced_df["spectrogram_type"] == spectrogram_type
        ]
        for vowel_label in plotted_vowels:
            plot_df = spectrogram_df[spectrogram_df["vowel_label"] == vowel_label]
            if len(plot_df) == 0:
                continue
            fig.add_trace(
                go.Scatter3d(
                    x=plot_df["pc1"], y=plot_df["pc2"], z=plot_df["pc3"],
                    mode="markers", name=vowel_label, legendgroup=vowel_label,
                    marker={"size": 3, "color": colors[vowel_label]},
                    customdata=plot_df[
                        [
                            "word_ref",
                            "vowel_index",
                            "vowel_label",
                            "spectrogram_type",
                        ]
                    ],
                    hovertemplate=(
                        "word_ref=%{customdata[0]}<br>"
                        "vowel_index=%{customdata[1]}<br>"
                        "vowel_label=%{customdata[2]}<br>"
                        "spectrogram_type=%{customdata[3]}<br>"
                        "pc1=%{x}<br>pc2=%{y}<br>pc3=%{z}<extra></extra>"
                    ),
                    visible=spectrogram_type == "source",
                    showlegend=spectrogram_type == "source",
                )
            )
    buttons = []
    for spectrogram_type in spectrogram_types:
        visible = [trace.customdata[0][3] == spectrogram_type for trace in fig.data]
        buttons.append(
            {
                "label": spectrogram_type,
                "method": "update",
                "args": [
                    {"visible": visible, "showlegend": visible},
                    {
                        "title": (
                            "Spectrogram vowel embedding: "
                            f"{spectrogram_type}"
                        ),
                        "showlegend": True,
                    },
                ],
            }
        )
    fig.update_layout(
        title="Spectrogram vowel embedding: source",
        scene={
            "xaxis_title": "pc1",
            "yaxis_title": "pc2",
            "zaxis_title": "pc3",
        },
        updatemenus=[
            {
                "type": "buttons",
                "direction": "right",
                "buttons": buttons,
                "x": 0,
                "y": 1.12,
            }
        ],
    )
    fig.write_html(embed_plot)
    return int(combined_df["item_index"].nunique())


def plot_aud_vowel_distance(vowel_distance_store, embed_plot):
    """Plot within-word vowel distance and cosine similarity."""
    spectrogram_types = ["source", "target", "pred"]
    pair_df = pd.DataFrame(vowel_distance_store)
    if len(pair_df) == 0:
        return 0
    spectrogram_dtype = pd.CategoricalDtype(
        categories=spectrogram_types,
        ordered=True,
    )
    pair_df["spectrogram_type"] = pair_df["spectrogram_type"].astype(
        spectrogram_dtype
    )
    pair_df = pair_df.sort_values(["item_index", "spectrogram_type"])
    combined_pairs = {}
    for item_index in sorted(pair_df["item_index"].unique()):
        item_df = pair_df[pair_df["item_index"] == item_index]
        item_df = item_df.sort_values("spectrogram_type")
        combined_pairs[item_index] = ", ".join(item_df["vowel_pair"].tolist())
    pair_df["combined_vowel_pair"] = pair_df["item_index"].map(combined_pairs)
    plotted_pairs = sorted(pair_df["combined_vowel_pair"].unique())
    colors = {
        pair: _rgb_to_hex(color)
        for pair, color in _build_color_map(plotted_pairs, COLOR_PALETTE).items()
    }

    fig = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"type": "xy"}, {"type": "xy"}]],
        subplot_titles=["Euclidean distance", "Cosine similarity"],
    )
    mean_df = pair_df.groupby("spectrogram_type", observed=True)[
        ["euclidean", "cosine"]
    ].mean()
    mean_df = mean_df.reindex(spectrogram_types).reset_index()
    for column, title, showlegend, col in (
        ("euclidean", "mean euclidean", True, 1),
        ("cosine", "mean cosine", False, 2),
    ):
        fig.add_trace(
            go.Scatter(
                x=mean_df["spectrogram_type"],
                y=mean_df[column],
                mode="lines+markers",
                name="overall mean",
                legendgroup="overall mean",
                line={"color": "black", "width": 5},
                marker={"size": 8, "color": "black"},
                hovertemplate=(
                    f"spectrogram_type=%{{x}}<br>{title}=%{{y}}<extra></extra>"
                ),
                showlegend=showlegend,
            ),
            row=1,
            col=col,
        )
    for pair in plotted_pairs:
        plot_df = pair_df[pair_df["combined_vowel_pair"] == pair]
        plot_df = plot_df.sort_values(["spectrogram_type", "word_ref"])
        pair_mean_df = plot_df.groupby("spectrogram_type", observed=True)[
            ["euclidean", "cosine"]
        ].mean()
        pair_mean_df = pair_mean_df.reindex(spectrogram_types).reset_index()
        customdata = plot_df[
            ["word_ref", "combined_vowel_pair", "vowel_pair", "first_vowel", "second_vowel"]
        ]
        for column, col, showlegend in (("euclidean", 1, True), ("cosine", 2, False)):
            fig.add_trace(
                go.Scatter(
                    x=plot_df["spectrogram_type"], y=plot_df[column], mode="markers",
                    name=pair, legendgroup=pair,
                    marker={"size": 5, "color": colors[pair], "opacity": 0.65},
                    customdata=customdata,
                    hovertemplate=(
                        "word_ref=%{customdata[0]}<br>"
                        "combined_vowel_pair=%{customdata[1]}<br>"
                        "vowel_pair=%{customdata[2]}<br>"
                        "first_vowel=%{customdata[3]}<br>"
                        "second_vowel=%{customdata[4]}<br>"
                        f"spectrogram_type=%{{x}}<br>{column}=%{{y}}<extra></extra>"
                    ),
                    showlegend=showlegend,
                ), row=1, col=col,
            )
            fig.add_trace(
                go.Scatter(
                    x=pair_mean_df["spectrogram_type"], y=pair_mean_df[column],
                    mode="lines+markers", name=f"{pair} mean", legendgroup=pair,
                    line={"color": colors[pair], "width": 3},
                    marker={"size": 7, "color": colors[pair]},
                    hovertemplate=(
                        f"combined_vowel_pair={pair}<br>spectrogram_type=%{{x}}<br>"
                        f"mean {column}=%{{y}}<extra></extra>"
                    ),
                    showlegend=False,
                ), row=1, col=col,
            )
    fig.update_layout(
        title="Within-word spectrogram vowel relation",
        legend={"groupclick": "togglegroup"},
    )
    for col in (1, 2):
        fig.update_xaxes(
            title_text="spectrogram type",
            categoryorder="array",
            categoryarray=spectrogram_types,
            row=1,
            col=col,
        )
    fig.update_yaxes(title_text="distance", row=1, col=1)
    fig.update_yaxes(title_text="similarity", row=1, col=2)
    fig.write_html(embed_plot)
    return int(pair_df["item_index"].nunique())
