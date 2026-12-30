



import os
import pandas as pd
import matplotlib.pyplot as plt
from dcmfanet_core import load_omics_data, run_dcmf_cv, plot_roc_curves_cv

#


def main():
    data_dir = "D:/Article/dataset/datanew/liver/"#/datanew
    mrna_path = data_dir + "exp.csv"
    meth_path = data_dir + "methy.csv"
    mirna_path = data_dir + "mirna.csv"
    label_path = data_dir + "labels.csv"

    # Balanced feature counts
    X1, X2, X3, y, _ = load_omics_data(
        mrna_path, meth_path, mirna_path, label_path,
        n_features_mrna=2000,
        n_features_meth=2000,
        n_features_mirna=500,
        batch_correct=True,
        batch_labels=None,
        feature_orders=None,
        use_mi=False
    )

    output_base = data_dir + "results_finalnew1/"
    os.makedirs(output_base, exist_ok=True)
    out_dir = os.path.join(output_base, "main_cv")
    os.makedirs(out_dir, exist_ok=True)

    loss_weights = (1.0, 0.01, 0.01, 0.001)
    #loss_weights = (1.0, 0.0, 0.0, 0.0)

    results, fused_reps, train_histories, summary, all_test_probs, all_test_labels = run_dcmf_cv(
        X1, X2, X3, y,
        n_folds=5,
        n_trials=10,#10,15
        epochs=100,
        loss_weights=loss_weights,
        encoder_type='mlp',          # or 'lstm'
        graph_metric='pearson',
        use_smote=True,
        use_focal=False,
        focal_gamma=0.5,             # lowered from 2.0,0.5
        early_stopping_patience=200,  #200 increased patience
        record_train_val=True,
        save_dir=out_dir
    )

    # Save results
    df_results = pd.DataFrame(results)
    df_results.to_csv(os.path.join(out_dir, "dcmfanet_cv_results.csv"), index=False)
    with pd.ExcelWriter(os.path.join(out_dir, "dcmfanet_cv_results.xlsx")) as writer:
        df_results.to_excel(writer, sheet_name="DCMFANet", index=False)
    summary_df = pd.DataFrame(summary).T
    summary_df.to_csv(os.path.join(out_dir, "summary_metrics.csv"))

    # ROC curves
    plot_roc_curves_cv(all_test_probs, all_test_labels, out_dir)

    # Per‑fold bar plot
    metrics_to_plot = ['accuracy', 'f1', 'auc']
    fig, axes = plt.subplots(1, len(metrics_to_plot), figsize=(15, 5))
    for idx, metric in enumerate(metrics_to_plot):
        ax = axes[idx]
        ax.bar(df_results['fold'], df_results[metric],
               yerr=df_results[metric].std() / 2,
               capsize=5, alpha=0.7, color='skyblue')
        ax.axhline(df_results[metric].mean(), color='red', linestyle='--', label='Mean')
        ax.set_xlabel('Fold')
        ax.set_ylabel(metric.upper())
        ax.set_title(f'DCMFANet {metric.upper()} per fold')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "dcmfanet_per_fold.jpg"), dpi=300, bbox_inches='tight')
    plt.close()

    # Training curves (last fold)
    if train_histories:
        hist = train_histories[-1]
        fig, ax1 = plt.subplots(figsize=(10, 5))
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss', color='tab:red')
        ax1.plot(hist['train_loss'], color='tab:red', label='Train Loss')
        ax1.tick_params(axis='y', labelcolor='tab:red')
        ax2 = ax1.twinx()
        ax2.set_ylabel('Accuracy', color='tab:blue')
        ax2.plot(hist['train_acc'], color='tab:blue', linestyle='--', label='Train Acc')
        #ax2.plot(hist['val_acc'], color='tab:green', linestyle='-.', label='Val Acc')
        ax2.tick_params(axis='y', labelcolor='tab:blue')
        plt.title(f'Training Curves (Fold {hist["fold"]}) with Early Stopping')
        fig.tight_layout()
        plt.savefig(os.path.join(out_dir, "training_curves.jpg"), dpi=300)
        plt.close()

    print(f"\n✅ Main CV results saved to {out_dir}")


if __name__ == "__main__":
    main()



