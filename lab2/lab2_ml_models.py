# %% [markdown]
# # Cognitive Modeling (INFOMCM) – Lab 2: Machine learning models (PyCharm version)
# **Data:** fMRI responses of 100 voxels (high-level visual cortex) to 88 object images,
# for two subjects (S1, S2), plus category labels and a behavioural dissimilarity matrix.
#
# Project layout (PyCharm / GitHub):
#   lab2/
#     lab2_ml_models.py        <- this script
#     requirements.txt
#     data/                    <- the 5 data files from Brightspace
#     figures/                 <- created automatically, all plots saved here
#
# Run: right-click this file in PyCharm -> Run 'lab2_ml_models'
#      (or in a terminal: python lab2_ml_models.py)
# Set SHOW_PLOTS = True below if you also want every plot to pop up in a window.

# %% Setup
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn import svm
from sklearn.model_selection import LeaveOneOut, StratifiedKFold, cross_val_score
from sklearn.manifold import MDS

np.random.seed(42)
warnings.filterwarnings("ignore", category=FutureWarning)  # harmless sklearn MDS notices

# --- paths: relative to THIS file, so it works whatever PyCharm's working directory is
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

SHOW_PLOTS = False   # True -> each figure opens in a window (close it to continue)


def finish(filename):
    """Save the current figure to figures/ and show it (optionally)."""
    plt.tight_layout()
    plt.savefig(FIG_DIR / filename, dpi=150)
    print(f"[saved] figures/{filename}")
    if SHOW_PLOTS:
        plt.show()
    plt.close()


# --- load data -------------------------------------------------------------
S1 = pd.read_csv(DATA_DIR / "NeuralResponses_S1.txt").values          # (88 images, 100 voxels)
S2 = pd.read_csv(DATA_DIR / "NeuralResponses_S2.txt").values          # (88 images, 100 voxels)
cat_vectors = pd.read_csv(DATA_DIR / "CategoryVectors.txt").values    # (88 images, 12 categories)
cat_labels = pd.read_csv(DATA_DIR / "CategoryLabels.txt", sep=" ").iloc[:, 0].tolist()

# The behaviour file has an index column first -> drop it
behaviour_rdm = np.loadtxt(DATA_DIR / "BehaviourRDM.csv", delimiter=",", skiprows=1)[:, 1:]

print("S1:", S1.shape, " S2:", S2.shape)
print("Category vectors:", cat_vectors.shape, " Behaviour RDM:", behaviour_rdm.shape)
print("Categories:", cat_labels)

# Named category masks (column order = CategoryLabels.txt)
animate   = cat_vectors[:, 0] == 1
inanimate = cat_vectors[:, 1] == 1
human     = cat_vectors[:, 2] == 1
nonhuman  = cat_vectors[:, 3] == 1
body      = cat_vectors[:, 4] == 1
face      = cat_vectors[:, 5] == 1
natural   = cat_vectors[:, 6] == 1
artificial = cat_vectors[:, 7] == 1
print(f"animate={animate.sum()}, inanimate={inanimate.sum()}, faces={face.sum()}, "
      f"bodies={body.sum()}, natural={natural.sum()}, artificial={artificial.sum()}")

# %% [markdown]
# ---
# # Part 1 – Univariate analysis (does the *average* response differ?)

# %% 1A – mean response to animate vs inanimate images (S1)
# Average over the 100 voxels -> one value per image
img_mean_S1 = S1.mean(axis=1)
anim_vals, inanim_vals = img_mean_S1[animate], img_mean_S1[inanimate]

means = [anim_vals.mean(), inanim_vals.mean()]
sems  = [stats.sem(anim_vals), stats.sem(inanim_vals)]

plt.figure(figsize=(4, 4.5))
plt.bar(["Animate", "Inanimate"], means, yerr=sems, capsize=8,
        color=["tab:orange", "tab:blue"])
plt.ylabel("Mean response across voxels (a.u.)")
plt.title("S1: mean response per category\n(error bars = SEM over images)")
plt.axhline(0, color="black", lw=0.8)
finish("fig_1A_mean_response.png")
print(f"Animate mean = {means[0]:.3f} (SEM {sems[0]:.3f}); "
      f"Inanimate mean = {means[1]:.3f} (SEM {sems[1]:.3f})")

# %% 1B – t-test animate vs inanimate (S1)
# Unit of observation = image (44 animate vs 44 inanimate) -> independent-samples t-test
t_ind, p_ind = stats.ttest_ind(anim_vals, inanim_vals)
df_ind = len(anim_vals) + len(inanim_vals) - 2
print(f"Independent t-test (images):  t({df_ind}) = {t_ind:.2f}, p = {p_ind:.4f}  ->",
      "significant" if p_ind < .05 else "not significant")

# Alternative, in case the handout asks for voxels as the unit:
# per voxel mean animate vs mean inanimate -> paired t-test over 100 voxels
vox_anim, vox_inanim = S1[animate].mean(axis=0), S1[inanimate].mean(axis=0)
t_rel, p_rel = stats.ttest_rel(vox_anim, vox_inanim)
print(f"(Alternative) paired t-test (voxels): t({len(vox_anim)-1}) = {t_rel:.2f}, p = {p_rel:.4f}")

# %% 1C – mean difference (animate − inanimate) per voxel (S1)
def mean_diff_per_voxel(data):
    """Animate minus inanimate mean response, for every voxel."""
    return data[animate].mean(axis=0) - data[inanimate].mean(axis=0)

diff_S1 = mean_diff_per_voxel(S1)

plt.figure(figsize=(10, 4))
plt.bar(np.arange(1, 101), diff_S1, color=np.where(diff_S1 > 0, "tab:orange", "tab:blue"))
plt.axhline(0, color="black", lw=0.8)
plt.xlabel("Voxel"); plt.ylabel("Mean response difference\n(animate − inanimate)")
plt.title("S1: animate − inanimate difference per voxel "
          "(orange = prefers animate, blue = prefers inanimate)")
finish("fig_1C_diff_per_voxel_S1.png")

print(f"Voxels preferring animate: {(diff_S1 > 0).sum()}, preferring inanimate: {(diff_S1 < 0).sum()}")
print(f"Mean difference across voxels = {diff_S1.mean():.3f}")

# How many voxels individually show a significant difference?
t_vox, p_vox = stats.ttest_ind(S1[animate], S1[inanimate], axis=0)
print(f"Voxels with p < .05 (uncorrected): {(p_vox < .05).sum()} / 100; "
      f"Bonferroni (p < .0005): {(p_vox < .05/100).sum()} / 100")

# %% 1D – is the voxel pattern of differences consistent across subjects? (S1 vs S2)
diff_S2 = mean_diff_per_voxel(S2)
r_12, p_12 = stats.pearsonr(diff_S1, diff_S2)
print(f"S2: voxels preferring animate: {(diff_S2 > 0).sum()}, mean diff = {diff_S2.mean():.3f}")
print(f"Correlation of S1 and S2 difference profiles: r = {r_12:.2f}, p = {p_12:.3g}")
print("(Note: in real fMRI, voxel k in S1 is not guaranteed to be the same brain location as "
      "voxel k in S2; a high r means the two subjects' voxel-wise preferences line up.)")

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for a, d, name in zip(ax, [diff_S1, diff_S2], ["S1", "S2"]):
    a.bar(np.arange(1, 101), d, color=np.where(d > 0, "tab:orange", "tab:blue"))
    a.axhline(0, color="black", lw=0.8); a.set_title(name); a.set_xlabel("Voxel")
ax[0].set_ylabel("Animate − inanimate")
finish("fig_1D_diff_S1_vs_S2.png")

# %% [markdown]
# ---
# # Part 2 – Decoding with a linear SVM (is the category in the *pattern*?)

# %% 2A – linear SVM: animate vs inanimate
y = animate.astype(int)          # 1 = animate, 0 = inanimate

# (i) within-subject, leave-one-image-out cross-validation on S1
clf = svm.SVC(kernel="linear")
loo_acc_S1 = cross_val_score(clf, S1, y, cv=LeaveOneOut()).mean()
print(f"S1 leave-one-out accuracy: {loo_acc_S1:.3f}")

# (ii) simple split: train on half the images of each category, test on the other half
rng = np.random.default_rng(0)
train_idx = np.concatenate([rng.choice(np.where(y == k)[0], 22, replace=False) for k in (0, 1)])
test_idx = np.setdiff1d(np.arange(88), train_idx)
clf_split = svm.SVC(kernel="linear").fit(S1[train_idx], y[train_idx])
split_acc = clf_split.score(S1[test_idx], y[test_idx])
print(f"S1 train-half / test-half accuracy: {split_acc:.3f} (train n={len(train_idx)}, test n={len(test_idx)})")

# (iii) S2, same procedure
loo_acc_S2 = cross_val_score(svm.SVC(kernel="linear"), S2, y, cv=LeaveOneOut()).mean()
print(f"S2 leave-one-out accuracy: {loo_acc_S2:.3f}")
print("Chance level = 0.50")

# %% 2B – SVM coefficients vs mean difference per voxel (S2)
clf_S2 = svm.SVC(kernel="linear").fit(S2, y)
coef_S2 = clf_S2.coef_.ravel()     # one weight per voxel; positive = pushes towards 'animate' (class 1)
r_coef, p_coef = stats.pearsonr(coef_S2, diff_S2)

plt.figure(figsize=(5.5, 5))
plt.scatter(diff_S2, coef_S2, alpha=0.75, edgecolor="k")
m, b = np.polyfit(diff_S2, coef_S2, 1)
xs = np.linspace(diff_S2.min(), diff_S2.max(), 50)
plt.plot(xs, m * xs + b, color="red", label=f"r = {r_coef:.2f}, p = {p_coef:.2g}")
plt.axhline(0, color="grey", lw=0.6); plt.axvline(0, color="grey", lw=0.6)
plt.xlabel("Mean response difference per voxel (animate − inanimate)")
plt.ylabel("SVM coefficient (weight) per voxel")
plt.title("S2: SVM weights vs univariate differences")
plt.legend(); finish("fig_2B_coef_vs_diff_S2.png")
print(f"Correlation between SVM weights and mean differences (S2): r = {r_coef:.2f}, p = {p_coef:.3g}")

# %% 2C – other distinctions: faces vs bodies, human vs non-human, natural vs artificial
def decode(data, mask_a, mask_b, label):
    sel = mask_a | mask_b
    X, yy = data[sel], mask_a[sel].astype(int)
    acc = cross_val_score(svm.SVC(kernel="linear"), X, yy, cv=LeaveOneOut()).mean()
    print(f"{label:28s} n={sel.sum():2d}  LOO accuracy = {acc:.3f}")
    return acc

results_2C = {}
for subj_name, data in [("S1", S1), ("S2", S2)]:
    print(f"--- {subj_name}")
    results_2C[(subj_name, "animate vs inanimate")] = decode(data, animate, inanimate, "animate vs inanimate")
    results_2C[(subj_name, "faces vs bodies")]      = decode(data, face, body, "faces vs bodies")
    results_2C[(subj_name, "human vs non-human")]   = decode(data, human, nonhuman, "human vs non-human (animate)")
    results_2C[(subj_name, "natural vs artificial")] = decode(data, natural, artificial, "natural vs artificial")

labels_2C = ["animate vs inanimate", "faces vs bodies", "human vs non-human", "natural vs artificial"]
x = np.arange(len(labels_2C))
plt.figure(figsize=(8, 4))
plt.bar(x - 0.2, [results_2C[("S1", l)] for l in labels_2C], 0.4, label="S1")
plt.bar(x + 0.2, [results_2C[("S2", l)] for l in labels_2C], 0.4, label="S2")
plt.axhline(0.5, color="red", ls="--", label="chance")
plt.xticks(x, labels_2C, rotation=15); plt.ylabel("Leave-one-out accuracy"); plt.ylim(0, 1)
plt.legend(); plt.title("Linear SVM decoding accuracy per distinction")
finish("fig_2C_decoding.png")

# %% 2D – is the accuracy above chance? Permutation test + generalisation across subjects
def permutation_test(data, yy, n_perm=1000, cv=None):
    cv = cv or StratifiedKFold(n_splits=4, shuffle=True, random_state=0)
    observed = cross_val_score(svm.SVC(kernel="linear"), data, yy, cv=cv).mean()
    null = np.array([cross_val_score(svm.SVC(kernel="linear"), data,
                                     np.random.permutation(yy), cv=cv).mean()
                     for _ in range(n_perm)])
    p = (np.sum(null >= observed) + 1) / (n_perm + 1)
    return observed, null, p

obs, null, p_perm = permutation_test(S1, y, n_perm=1000)
plt.figure(figsize=(6, 4))
plt.hist(null, bins=30, color="grey", alpha=0.8, label="shuffled labels (null)")
plt.axvline(obs, color="red", lw=2, label=f"observed = {obs:.2f}")
plt.xlabel("4-fold cross-validated accuracy"); plt.ylabel("Count")
plt.title(f"S1 animate vs inanimate: permutation test (p = {p_perm:.4f})")
plt.legend(); finish("fig_2D_permutation.png")
print(f"Observed accuracy = {obs:.3f}; permutation p = {p_perm:.4f}")

# Train on one subject, test on the other (voxels are NOT anatomically matched -> expect ~chance)
acc_12 = svm.SVC(kernel="linear").fit(S1, y).score(S2, y)
acc_21 = svm.SVC(kernel="linear").fit(S2, y).score(S1, y)
print(f"Train S1 -> test S2: {acc_12:.3f};  Train S2 -> test S1: {acc_21:.3f}")

# %% [markdown]
# ---
# # Part 3 – Representational similarity analysis (RSA)

# %% 3A – representational dissimilarity matrix (RDM): 1 − Pearson correlation
def compute_rdm(data):
    """data: images x voxels. Returns images x images matrix of 1 - Pearson r."""
    return 1 - np.corrcoef(data)

rdm_S1, rdm_S2 = compute_rdm(S1), compute_rdm(S2)

fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
for ax, rdm, name in zip(axes, [rdm_S1, rdm_S2], ["S1", "S2"]):
    im = ax.imshow(rdm, cmap="viridis")
    ax.set_title(f"Neural RDM {name} (1 − Pearson r)")
    ax.set_xlabel("Image"); ax.set_ylabel("Image")
    for pos in [44]:                          # animate (0-43) | inanimate (44-87)
        ax.axhline(pos - 0.5, color="white", lw=1); ax.axvline(pos - 0.5, color="white", lw=1)
    fig.colorbar(im, ax=ax, fraction=0.046, label="Dissimilarity")
finish("fig_3A_rdms.png")
print("Images 1-44 are animate (bodies, faces), 45-88 inanimate (natural, artificial).")

# %% 3B – statistics on dissimilarities: within-category vs between-category (S1)
iu = np.triu_indices(88, k=1)           # upper triangle, no diagonal -> each pair once
pair_a, pair_b = iu

def pair_groups(rdm):
    d = rdm[iu]
    a_a = animate[pair_a] & animate[pair_b]           # animate-animate
    i_i = inanimate[pair_a] & inanimate[pair_b]       # inanimate-inanimate
    between = animate[pair_a] != animate[pair_b]      # animate-inanimate
    return d[a_a], d[i_i], d[between]

aa, ii, between = pair_groups(rdm_S1)
within = np.concatenate([aa, ii])

t_wb, p_wb = stats.ttest_ind(within, between)
print(f"n pairs: animate-animate={len(aa)}, inanimate-inanimate={len(ii)}, between={len(between)}")
print(f"Mean dissimilarity: within={within.mean():.3f}, between={between.mean():.3f}")
print(f"Within vs between: t({len(within)+len(between)-2}) = {t_wb:.2f}, p = {p_wb:.3g}")

t_ai, p_ai = stats.ttest_ind(aa, ii)
print(f"Animate-animate ({aa.mean():.3f}) vs inanimate-inanimate ({ii.mean():.3f}): "
      f"t({len(aa)+len(ii)-2}) = {t_ai:.2f}, p = {p_ai:.3g}")

t_ab, p_ab = stats.ttest_ind(aa, between)
print(f"Animate-animate vs between: t({len(aa)+len(between)-2}) = {t_ab:.2f}, p = {p_ab:.3g}")

# %% 3C – plot of the DISSIMILARITY values that were tested in 3B
groups = {"Within animate": aa, "Within inanimate": ii,
          "Within (both)": within, "Between\n(animate–inanimate)": between}
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

# left: means + SEM (what the t-test compares)
axes[0].bar(groups.keys(), [g.mean() for g in groups.values()],
            yerr=[stats.sem(g) for g in groups.values()], capsize=6,
            color=["tab:orange", "tab:blue", "tab:green", "tab:red"])
axes[0].set_ylabel("Dissimilarity (1 − Pearson r)")
axes[0].set_title("S1: mean dissimilarity per pair type (± SEM)")
axes[0].tick_params(axis="x", labelsize=8)

# right: full distributions
axes[1].boxplot(list(groups.values()), showmeans=True)
axes[1].set_xticks(range(1, len(groups) + 1))
axes[1].set_xticklabels(list(groups.keys()))
axes[1].set_ylabel("Dissimilarity (1 − Pearson r)")
axes[1].set_title("S1: distribution of dissimilarities")
axes[1].tick_params(axis="x", labelsize=8)
finish("fig_3C_dissimilarities.png")

# %% 3D – visualise the representational geometry (MDS) + S1/S2 RDM agreement
mds = MDS(n_components=2, dissimilarity="precomputed", random_state=0)
coords = mds.fit_transform(rdm_S1)
colors = np.select([face, body, natural, artificial],
                   ["tab:red", "tab:orange", "tab:green", "tab:blue"], "grey")
plt.figure(figsize=(6, 6))
for c, lab in [("tab:red", "faces"), ("tab:orange", "bodies"),
               ("tab:green", "natural objects"), ("tab:blue", "artificial objects")]:
    sel = colors == c
    plt.scatter(coords[sel, 0], coords[sel, 1], c=c, label=lab, edgecolor="k", s=50)
plt.legend(); plt.title("S1: 2-D MDS of the neural RDM"); plt.xticks([]); plt.yticks([])
finish("fig_3D_mds.png")

rho_12, p_rho12 = stats.spearmanr(rdm_S1[iu], rdm_S2[iu])
print(f"RDM S1 vs RDM S2: Spearman rho = {rho_12:.3f}, p = {p_rho12:.3g}")
print("(RDMs CAN be compared across subjects even though voxels can't — "
      "the RDM abstracts away from which voxel is which.)")

# %% [markdown]
# ---
# # Part 4 – Comparing brain and behaviour

# %% 4 – neural RDM vs behavioural RDM
def compare_rdms(rdm_a, rdm_b):
    return stats.spearmanr(rdm_a[iu], rdm_b[iu])

rdm_avg = (rdm_S1 + rdm_S2) / 2
for name, rdm in [("S1", rdm_S1), ("S2", rdm_S2), ("mean S1+S2", rdm_avg)]:
    rho, p = compare_rdms(rdm, behaviour_rdm)
    print(f"Neural {name:10s} vs behaviour: Spearman rho = {rho:.3f}, p = {p:.3g}")

# Permutation test (shuffle image order of one RDM): pairs are not independent,
# so this is a more appropriate p-value than the parametric one above
def rdm_permutation_test(rdm_a, rdm_b, n_perm=5000):
    observed = stats.spearmanr(rdm_a[iu], rdm_b[iu])[0]
    null = np.empty(n_perm)
    for k in range(n_perm):
        perm = np.random.permutation(88)
        null[k] = stats.spearmanr(rdm_a[np.ix_(perm, perm)][iu], rdm_b[iu])[0]
    return observed, null, (np.sum(null >= observed) + 1) / (n_perm + 1)

obs4, null4, p4 = rdm_permutation_test(rdm_S1, behaviour_rdm, n_perm=2000)
print(f"S1 vs behaviour, permutation p = {p4:.4f}")

fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
im = axes[0].imshow(behaviour_rdm, cmap="viridis"); axes[0].set_title("Behavioural RDM")
fig.colorbar(im, ax=axes[0], fraction=0.046)
im = axes[1].imshow(rdm_S1, cmap="viridis"); axes[1].set_title("Neural RDM S1")
fig.colorbar(im, ax=axes[1], fraction=0.046)
axes[2].scatter(behaviour_rdm[iu], rdm_S1[iu], s=4, alpha=0.3)
axes[2].set_xlabel("Behavioural dissimilarity"); axes[2].set_ylabel("Neural dissimilarity S1")
axes[2].set_title(f"Spearman rho = {obs4:.2f}, permutation p = {p4:.4f}")
finish("fig_4_brain_vs_behaviour.png")

# Within- vs between-category structure in behaviour (same test as 3B)
b_aa, b_ii, b_between = pair_groups(behaviour_rdm)
tb, pb = stats.ttest_ind(np.concatenate([b_aa, b_ii]), b_between)
print(f"Behaviour: within={np.concatenate([b_aa,b_ii]).mean():.3f}, between={b_between.mean():.3f}, "
      f"t = {tb:.2f}, p = {pb:.3g}")

# %% [markdown]
# ---
# # Bonus – model RDMs from the category vectors
# Each category model predicts dissimilarity 0 for two images in the same category and 1 otherwise.
# Which categorical distinction best explains the brain and the behaviour?

# %% Bonus
def category_model_rdm(mask_a, mask_b=None):
    """0 = same category, 1 = different; pairs outside the two categories -> NaN."""
    lab = np.full(88, np.nan)
    lab[mask_a] = 1
    lab[mask_b if mask_b is not None else ~mask_a] = 0
    rdm = (lab[:, None] != lab[None, :]).astype(float)
    rdm[np.isnan(lab)[:, None] | np.isnan(lab)[None, :]] = np.nan
    return rdm

models = {
    "animate / inanimate": category_model_rdm(animate, inanimate),
    "face / body":         category_model_rdm(face, body),
    "human / non-human":   category_model_rdm(human, nonhuman),
    "natural / artificial": category_model_rdm(natural, artificial),
}

def rdm_corr_nan(model, target):
    m, t = model[iu], target[iu]
    ok = ~np.isnan(m)
    return stats.spearmanr(m[ok], t[ok])

rows = []
for mname, mrdm in models.items():
    for tname, trdm in [("Neural S1", rdm_S1), ("Neural S2", rdm_S2), ("Behaviour", behaviour_rdm)]:
        rho, p = rdm_corr_nan(mrdm, trdm)
        rows.append((mname, tname, rho, p))
bonus_df = pd.DataFrame(rows, columns=["Model", "Target", "Spearman rho", "p"])
print(bonus_df.pivot(index="Model", columns="Target", values="Spearman rho").round(3))

fig, axes = plt.subplots(1, 4, figsize=(16, 4))
for ax, (mname, mrdm) in zip(axes, models.items()):
    ax.imshow(mrdm, cmap="viridis"); ax.set_title(mname); ax.set_xticks([]); ax.set_yticks([])
plt.suptitle("Categorical model RDMs (grey/blank = pairs not covered by the model)")
finish("fig_bonus_model_rdms.png")

piv = bonus_df.pivot(index="Model", columns="Target", values="Spearman rho")
piv.plot(kind="bar", figsize=(8, 4.5))
plt.ylabel("Spearman rho with model RDM"); plt.xticks(rotation=15)
plt.title("How well does each categorical model explain brain and behaviour?")
plt.axhline(0, color="black", lw=0.8)
finish("fig_bonus_model_fit.png")
