import sys

def calc_cd(gt_seq, pred_seq):
    sys.path.append("/home/ec2-user/workspace/text2cad/Text2CAD/CadSeqProc")
    from CadSeqProc.utility.utils import chamfer_dist, normalize_pc
    # Generate ground truth points
    gt_points = (
        gt_seq
        .create_cad_model()
        .sample_points(n_points=8192)
        .points
    )
    # Generate predicted points
    pred_points = (
        pred_seq
        .create_cad_model()
        .sample_points(n_points=8192)
        .points
    )
    # Calculate Chamfer distance
    chamfer_distance = chamfer_dist(
        normalize_pc(gt_points),
        normalize_pc(pred_points),
    ) * 1000
    return chamfer_distance

def get_metrics(gt_seq, pred_seq, report_df):
    eval_dict = {}

    line_metrics = report_df[(report_df['line_total_gt'] > 0)][['line_recall', 'line_precision', 'line_f1']].mean() * 100
    eval_dict['line'] = {
        'recall': line_metrics['line_recall'],
        'precision': line_metrics['line_precision'],
        'f1': line_metrics['line_f1']
    }

    # Mean Recall, Precision, F1 for Arc
    arc_metrics = report_df[(report_df['arc_total_gt'] > 0)][['arc_recall', 'arc_precision', 'arc_f1']].mean() * 100
    eval_dict['arc'] = {
        'recall': arc_metrics['arc_recall'],
        'precision': arc_metrics['arc_precision'],
        'f1': arc_metrics['arc_f1']
    }

    # Mean Recall, Precision, F1 for Circle
    circle_metrics = report_df[(report_df['circle_total_gt'] > 0)][['circle_recall', 'circle_precision', 'circle_f1']].mean() * 100
    eval_dict['circle'] = {
        'recall': circle_metrics['circle_recall'],
        'precision': circle_metrics['circle_precision'],
        'f1': circle_metrics['circle_f1']
    }

    # Mean Recall, Precision, F1 for Extrusion
    ext_recall = report_df['num_ext'] / report_df['num_ext_gt']
    ext_precision = report_df['num_ext'] / report_df['num_ext_pred']
    ext_f1 = 2 * ext_recall * ext_precision / (ext_recall + ext_precision)
    extrusion_metrics = {
        'recall': ext_recall.mean() * 100,
        'precision': ext_precision.mean() * 100,
        'f1': ext_f1.mean() * 100
    }
    eval_dict.update({'extrusion': extrusion_metrics})

    
    # TODO Update Chamfer Distance
    # eval_dict['invalidity_ratio_percentage']=report_df['cd'][report_df['cd']<0].count()*100/len(report_df)
    eval_dict["cd"] = calc_cd(gt_seq, pred_seq)
    return eval_dict