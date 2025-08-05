import random
import os
import pickle
import pathlib
from orchestrator import Orchestrator
from agents import EvalAgent
import sys
import json
BASE_DIR = "/home/ec2-user/workspace/text2cad/outputs/experiments"

def setup_experiment(name):
    dir_path = pathlib.Path(os.path.join(BASE_DIR, name))
    dir_path.mkdir(parents=True, exist_ok=True)
    return dir_path

EVAL_SET = ['0045/00451931', '0061/00613292', '0084/00845159', '0041/00416393', '0075/00750899', '0052/00520271', '0076/00764265', '0075/00755524', '0071/00716434', '0014/00140777', '0046/00462147', '0041/00414828', '0090/00901502', '0050/00500271', '0018/00186262', '0017/00174323', '0087/00878331', '0026/00269315', '0027/00271384', '0087/00879680']
EVAL_SET2 = ['0021/00212862', '0088/00886357', '0006/00067862', '0009/00093007', '0045/00455193', '0006/00063307', '0019/00191055', '0054/00542924', '0075/00757441', '0049/00498557', '0056/00569052', '0011/00115013', '0078/00786269', '0026/00263610', '0059/00593382', '0020/00201632', '0042/00423700', '0055/00558649', '0058/00581435', '0096/00960571', '0098/00987553', '0028/00285864', '0018/00187097', '0070/00704035', '0042/00423744', '0015/00153341', '0085/00851945', '0025/00256209', '0096/00965653', '0045/00457865', '0035/00354842', '0053/00532809', '0006/00061589', '0052/00521339', '0068/00683691', '0063/00639217', '0027/00276353', '0020/00203457', '0011/00114589', '0071/00713587']
EVAL_SET3 = ['0042/00421923', '0073/00739092', '0068/00688519', '0053/00539595', '0006/00063105']
EVAL_SET4 = ['0012/00127159', '0068/00688905', '0095/00951601', '0015/00150671', '0082/00829518', '0030/00308489', '0082/00828995', '0034/00344991', '0038/00386848', '0063/00639485', '0077/00772538', '0050/00505884', '0018/00187016', '0063/00634700', '0067/00675557', '0003/00039580', '0032/00324708', '0005/00054085', '0018/00186257', '0070/00709497', '0053/00531251', '0081/00812250', '0028/00285670', '0055/00550436', '0078/00786843', '0057/00578960', '0066/00660662', '0081/00814305', '0059/00590701', '0073/00731495', '0015/00155210', '0014/00141151', '0099/00997331', '0045/00453180']
EVAL_SET4 = EVAL_SET4[:200]

def generate_references():
    for example in EVAL_SET:
        chunk, num = tuple(example.split("/"))

def get_descriptions():
    fn = "/home/ec2-user/workspace/text2cad/data/descriptions.txt"
    descriptions = {}
    f = open(fn, "r")
    for i in f.readlines():
        l = i.split(" ")
        if(len(l) == 1):
            continue
        descriptions[l[0].strip().strip("\tA")] = " ".join(l[1:]).strip()
    print(len(descriptions.keys()))
    return descriptions

def tries_to_render(descriptions):
    expdir = setup_experiment("can_render_claude")
    inputs = {}
    for example in EVAL_SET4:
        gt_cad = get_gt_cad(example)
        description = descriptions[example]
        print("Trying", example, description)
        inputs[example] = {"description" : descriptions[example]}
        orchestrator = Orchestrator(description, gt_cad=gt_cad, rl=True)
        response = orchestrator.loop()
        print(example, response["complete"], response["num_tries"])
        pathlib.Path(os.path.join(expdir, example)).mkdir(parents=True, exist_ok=True)
        fn = os.path.join(expdir, example + ".pkl")
        fn = pathlib.Path(fn)
        fn.touch()
        with open(fn, 'wb') as file:
            pickle.dump(response, file)

def gen_images(vec, ind):
    sys.path.append("/home/ec2-user/workspace/text2cad/Text2CAD/CadSeqProc")
    from cad_parts import render
    from cad_sequence import CADSequence
    pred_cad = CADSequence.from_vec(vec)
    images_dir = "/home/ec2-user/workspace/text2cad/outputs/baselineout/images"
    images=[f"{images_dir}/baseline_{ind}_angle_{i}.jpg" for i in range(0, 3)]
    render(pred_cad, output_dir=images_dir, filename_prefix=f"baseline_{ind}", angles=[(30, 30), (0, 90), (90, 0)])
    return pred_cad, images

def evaluate_baseline(descriptions):
    # expdir = setup_experiment("can_render_claude")
    inputs = {}
    f = "/home/ec2-user/workspace/text2cad/outputs/baselineout/2025-02-25/21:00_d256_nl8_ca2/output.pkl"
    file = open(f, "rb")
    data = pickle.load(file)
    metrics_list = []
    for i in range(0,  len(EVAL_SET4)):
        cad_vec = data[i]["pred_cad_vec"]
        example = EVAL_SET4[i]
        gt_cad = get_gt_cad(example)
        description = descriptions[example]
        assert description == data[i]["text_prompt"]
        print("Trying", example, description)
        inputs[example] = {"description" : descriptions[example]}
        orchestrator = Orchestrator(description, gt_cad=gt_cad, rl=True)
        try:
            pred_cad, images = gen_images(cad_vec, i)
            response = None
            metrics = orchestrator.collect_metrics_baseline(pred_cad)
            metrics_list.append(metrics)
            print(metrics)
            if(response == None):
                print("Invalid response")
            else:
                response_str, response_dic = response
                avg = EvalAgent.compute_avg_score(response_dic)
                print("avg_score", avg)
            analysis = {"response": response, "metrics": metrics}
        except Exception as e:
            print(str(e))
        
        analysis = {"status": "failed"}
        expdir = "/home/ec2-user/workspace/text2cad/outputs/baselineout/evals"
        pathlib.Path(os.path.join(expdir, example)).mkdir(parents=True, exist_ok=True)
        fn = os.path.join(expdir, example + ".pkl")
        fn = pathlib.Path(fn)
        fn.touch()
        with open(fn, 'wb') as file:
            pickle.dump(analysis, file)
    return metrics_list

def read_pkl(expdir, example):
    pathlib.Path(os.path.join(expdir, example)).mkdir(parents=True, exist_ok=True)
    fn = os.path.join(expdir, example + ".pkl")
    fn = pathlib.Path(fn)
    fn.touch()
    with open(fn, 'rb') as file:
        return pickle.load(file)

def get_best_submission_llm(history):
    evaluations = [i.evaluation for i in history if i.evaluation != None]
    print(len(evaluations))
    judged = [i["llm_judge"] for i in evaluations if "llm_judge" in i]
    print(len(judged))
    def myFunc(e):
        return EvalAgent.compute_avg_score(e)

    judged.sort(key=myFunc, reverse=True)
    if(len(judged) == 0):
        return None
    return judged[0]

def display_agent():
    expdir = "/home/ec2-user/workspace/text2cad/outputs/experiments/can_render_claude"
    failed_count = 0
    eval_failed = 0
    
    det_bas = 0

    adherance = 0
    detail = 0
    consistency = 0
    corectness = 0

    count = 0

    metrics = []

    for i in range(0,  len(EVAL_SET4)):
        example = EVAL_SET4[i]
        raw_data = read_pkl(expdir, example)
        best_subm = get_best_submission_llm(raw_data["history"])
        if(best_subm == None):
            eval_failed+=1
        else:
            adherance+=best_subm["adherance"]
            detail+=best_subm["detail"]
            consistency+=best_subm["consistency"]
            corectness+=best_subm["corectness"]
            count+=1

    print(adherance // count, detail // count, consistency // count, corectness // count)

def get_metrics_summary(metrics):
    lines = [i['line'] for i in metrics if i['line']['f1'] != np.nan]
    extrusions = [i['line'] for i in metrics if i['line']['f1'] != np.nan]
    arcs = [i['line'] for i in metrics if i['line']['f1'] != np.nan]
    circles = [i['line'] for i in metrics if i['line']['f1'] != np.nan]
    print(lines)


def display_baselines():
    expdir = "/home/ec2-user/workspace/text2cad/outputs/baselineout/evals"
    failed_count = 0
    eval_failed = 0
    
    det_bas = 0

    adherance = 0
    detail = 0
    consistency = 0
    corectness = 0

    count = 0

    metrics = []

    for i in range(0,  len(EVAL_SET4)):
        example = EVAL_SET4[i]
        data = read_pkl(expdir, example)
        if(data == {"status": "failed"}):
            eval_failed+=1
        else:
            metrics.append(data["metrics"])
            print(data["metrics"])

    print(eval_failed)

    # print(adherance // count, detail // count, consistency // count, corectness // count)


def print_baseline_prompts(descriptions):
    print()
    for example in EVAL_SET4:
        description = descriptions[example]
        print(f'<prompt>{description}</prompt>')

def calc_num_attempts_to_render(descriptions):
    expdir = "/home/ec2-user/workspace/text2cad/outputs/experiments/can_render_claude"
    for example in EVAL_SET4:
        fn = os.path.join(expdir, example + ".pkl")
        with open(fn, 'rb') as file:
            result = pickle.load(file)
            sid = result["history"][-1].sid
            print(descriptions[example])
            print(example, result["complete"], result["num_tries"], sid)
            print()
            print()

def get_gt_cad(example):
    chunk, num = tuple(example.split("/"))
    sys.path.append("/home/ec2-user/workspace/text2cad/Text2CAD/CadSeqProc")
    base = "/home/ec2-user/workspace/text2cad/DeepCAD/data/cad_json"
    from cad_sequence import CADSequence
    json_path = f"{base}/{chunk}/{num}.json"
    with open(json_path, "r") as f:
        data = json.load(f)
    gt_cad = CADSequence.from_dict(all_stat=data)
    return gt_cad

def sample_examples(descriptions):
    l = list(descriptions.keys())
    print(random.sample(l,500))

def run_experiments():
    desc = get_descriptions()
    # print(desc)
    print(desc["0012/00127159"])
    # sample_examples(desc)
    # calc_num_attempts_to_render(desc)
    # tries_to_render(desc)
    # metrics_list = evaluate_baseline(desc)
    # get_metrics_summary(metrics_list)
    # print_baseline_prompts(desc)
    # display_baselines()
    # display_agent()

def main():
    print("hi")

if __name__ == "__main__":
    run_experiments()
