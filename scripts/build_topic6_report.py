"""Create the Chinese Word report from a verified experiment archive."""
import argparse
import csv
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from PIL import Image, ImageDraw, ImageFont

GROUPS = {"mini": "外部基线", "original": "原全小版", "audited": "证据核验版"}
STATUS = {"supported": "源码证据充分", "insufficient_evidence": "引用覆盖不足",
          "conflicting_or_wrong_value": "结论冲突或值错误", "missing": "未提交"}
BODY = {
    "任务与问题": [
        "科研仓库的说明文档往往描述默认设置，论文则描述方法设计。一次指定运行可能通过命令行、配置实验、检查点恢复或评估开关改变真正生效的实现。阅读者需要知道入口从哪里开始、配置在哪里覆盖、数据如何构造、模型走哪条分支，以及论文中的具体机制能在源码何处核对。面对 PyG 的归一化开关、nanoGPT 的层数恢复，或者 TorchVision 的指数滑动平均权重，这种区别会直接改变运行指南与方法解释。",
        "本文围绕一个固定的 Python 源码快照生成四类文档。项目说明交代结构与主实验，运行指南解释目标命令及参数，模块关系图展示入口、配置、数据和模型之间的有向关系，关键代码解释把论文方法条目连接到实现分支。每条任务还可以提供受控观察和关注字段。论文条目由任务给出，系统在快照中验证其对应实现，并标注生效情况与出处。",
        "本次关心的问题是，文档已有可定位的引用时，引用是否真正支持文字结论及图边。例如参数定义可以证实存在一个选项，而分支保护条件和调用语句一起才能证明运行路径。原系统可检查引用是否有效，新模块进一步检查这些引用的语义支持。我们分别观察它能否降低无证据交付，以及额外的推理成本。"
    ],
    "代表性 Agent 调研": [
        "候选方案包括 OpenHands、Aider 和 mini-SWE-agent。OpenHands 面向通用软件任务，支持本地、容器和远程运行后端。Aider 提供仓库地图和代码问答，工作流围绕开发者与模型共同编辑代码。mini-SWE-agent 在 SWE-bench 软件工程任务中使用过，有独立可调用的代理循环，可以记录模型回复、动作、工具反馈及结束状态。因此选用具有明确公开版本的 mini-SWE-agent 3.1.0，按同一组科研仓库任务测试。这些工具的既有编程成绩用于说明代表性，本实验单独测量文档任务表现。",
        "适配保留公开实现的 DefaultAgent、动作解析和历史截断。任务提示描述四类交付物，原来供命令执行的环境接口换成快照内的列目录、查找、读文件和读观测工具，补充分批提交及结构校验接口。三组看到相同的公开输入，调用同一个本地模型，交付通过相同格式渲染。基线自行决定调查顺序，能够根据工具结果继续查证和修正提交。"
    ],
    "系统结构与个人改进": [
        "项目以 Scitrail-MAS 的冻结运行源码起步。仓库索引提供受限的文本与符号搜索，读取结果附带快照版本和源码行号。任务控制器按入口与配置、数据与模型、训练评估与方法的顺序调研。结构化事实记录证据标识、作用域和版本。事实改变时，控制器沿依赖关系撤回失效结论，避免生成的指南继续使用旧参数。文档以有类型的段落和图节点、图边写入，最后经确定性渲染生成 Markdown 和 Mermaid。",
        "个人实现将文档中的段落或有向关系作为核验单位。核验器获得原始源码片段、适用的观察、目标命令以及已经引用的事实。它对每个单位给出支持、矛盾或证据不足，并给出具体理由和可搜索的符号。事实已获接受只表示它进入当前记忆，判断仍要回到源码。对于运行指南，执行验证级别与参数由结构检查器依据匹配的观察确定。",
        "发现问题后，控制器沿搜索词补读仓库，调用同一个模型修改受影响的内容，再复核修改部分。新的事实建议走现有事实接口并检查可见证据。仍缺支持的文字标记待核实，模块图删去缺证据的边。轨迹记录每个单位的引用、判断、补查和修订结果。工作流共用单例推理预算，耗尽时记录停止状态和已经有效的交付。改进组件可通过命令行开关关闭，以便运行原全小工作流。"
    ],
    "实验设置与评分": [
        "实验复用六个代码族的十五项固定任务，包含 nanoGPT、PyTorch 语言模型、PyG、Lightning Hydra Template、TorchVision 和 scikit-learn，共预标二十三项主要行为。任务覆盖命令行覆盖、条件归一化、旧说明与实际分支冲突、配置组合、参数恢复和早停验证划分等情形。原项目曾使用其中部分任务调试，因此本实验反映这组固定任务上的配对表现。",
        "每例比较三个系统。外部组为适配后的 mini-SWE-agent，原全小组保留 Scitrail 的原调查和文档生成过程，核验组在后者基础上增加文档审核与修复。外部组与核验组的差异包含架构和工作流区别，原全小组与核验组的对比用于诊断新增环节。所有调用使用同一个 Qwen3.8-27B 开源权重部署，固定温度、种子、单次输出上限、请求数和时间窗口，逐例轮换组别顺序并串行采集。每次有效响应的令牌量来自服务端，失败请求仍计入请求次数。",
        "评分从落盘证据、事实、源码和文档复算。主要行为需要给出正确类型的值和一条充分的源码证据路径。证据路径可以包含多个必要位置，也接受预先列出的等价路径。原交付口径要求主要行为和入口通过，并成功交付三个文字文档。严格交付另外检查模块图关系和文档规定的引用覆盖。表中分别报告各类产物、支持率、严格交付和开销，核验器给自身产物的判断只作为运行反馈。"
    ],
    "局限与复现": [
        "这组实验使用静态源码和给定的受控观察。指南中的执行验证级别只适用于匹配的观察，无法由命令字符串推断训练已经完成。论文方法目前通过任务条目提供，仓库入口默认也可以由用户指定。这使复现时的输入与目标清楚，同时限制了对任意仓库自主寻找关联论文和识别所有可运行入口的结论。",
        "评分覆盖固定关键行为、所列证据路径和结构化引用，仍有未被逐句标注的自然语言。核验器和写作者调用同一个模型，二者可能共享对框架或上下文的误读。把无法认证的内容搁置会使输出更保守，也可能减少可交付图边。结果应结合真实轨迹、保留的覆盖检查和单独的开销统计理解。",
        "仓库提供 Python 3.12 锁定依赖、源码和数据快照、提示词、评分脚本与运行入口。在线运行需可用的本地兼容模型服务，离线校验可根据归档验证模型响应摘要、产物清单并重新评分。机器负载、推理服务版本、量化、缓存和硬件会影响耗时。迁移前的全小轨迹按原评分回算为十五例中五例原交付通过、三例严格交付通过，历史记录仅用于检查迁移与设计实验。"
    ],
}


def font(size):
    path = Path("C:/Windows/Fonts/msyh.ttc")
    return ImageFont.truetype(str(path), size)


def draw_flow(path):
    im = Image.new("RGB", (1480, 335), "#ffffff")
    ink = "#172e42"
    draw = ImageDraw.Draw(im)
    boxes = [
        (24, "任务与仓库", "命令、条目、快照"),
        (316, "检索并追踪", "入口、数据、模型"),
        (608, "文档初稿", "段落、图边、引用"),
        (900, "证据核验", "支持、矛盾、缺证据"),
        (1192, "发布与记账", "四类文档与轨迹"),
    ]
    for x, title, note in boxes:
        draw.rounded_rectangle((x, 40, x + 252, 156), 16, fill="#e9f2f5", outline="#6d8da0", width=2)
        draw.text((x + 126, 76), title, font=font(31), fill=ink, anchor="mm")
        draw.text((x + 126, 120), note, font=font(21), fill=ink, anchor="mm")
        if x > 24:
            draw.line((x - 39, 98, x - 6, 98), fill="#35657e", width=4)
            draw.polygon([(x - 5, 98), (x - 15, 91), (x - 15, 105)], fill="#35657e")
    draw.line([(1026, 157), (1026, 212), (732, 212), (732, 158)], fill="#3d745b", width=4)
    draw.polygon([(732, 158), (724, 169), (740, 169)], fill="#3d745b")
    draw.text((770, 259), "发现证据缺口后补查、局部改写并复核", font=font(25), fill="#2c5e4a", anchor="mm")
    im.save(path)


def draw_comparison(path, rows):
    im = Image.new("RGB", (1480, 400), "white")
    d = ImageDraw.Draw(im)
    ink = "#172e42"
    d.text((300, 30), "按原口径交付通过", font=font(30), fill=ink)
    d.text((852, 30), "每例平均总 Token", font=font(30), fill=ink)
    cap = max(((v["input_tokens"] + v["output_tokens"]) / v["cases"] for v in rows.values()), default=1) or 1
    for i, (group, name) in enumerate(GROUPS.items()):
        if group not in rows:
            continue
        row = rows[group]
        y = 108 + i * 85
        tokens = (row["input_tokens"] + row["output_tokens"]) / row["cases"]
        d.text((35, y + 20), name, font=font(28), fill=ink, anchor="lm")
        for x, fill, part, label in (
            (300, "#386c91", row["delivery_pass"] / row["cases"], f"{row['delivery_pass']}/{row['cases']}"),
            (852, "#39765f", tokens / cap, f"{tokens:,.0f}"),
        ):
            d.rectangle((x, y, x + 340, y + 37), fill="#eef2f3")
            if part:
                d.rectangle((x, y, x + round(340 * part), y + 37), fill=fill)
            d.text((x + 355, y + 17), label, font=font(26), fill=ink, anchor="lm")
    im.save(path)


def table(document, caption, headers, rows):
    label = document.add_paragraph(caption, style="Caption")
    label.paragraph_format.keep_with_next = True
    output = document.add_table(rows=1, cols=len(headers))
    output.style = "Light Shading Accent 1"
    output.autofit = True
    for cell, text in zip(output.rows[0].cells, headers):
        cell.text = text
    repeat = OxmlElement("w:tblHeader")
    output.rows[0]._tr.get_or_add_trPr().append(repeat)
    for values in rows:
        for cell, text in zip(output.add_row().cells, values):
            cell.text = str(text)
    for row in output.rows:
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        for number, cell in enumerate(row.cells):
            for p in cell.paragraphs:
                p.paragraph_format.space_after = Pt(3)
                if number and row != output.rows[0]:
                    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                for run in p.runs:
                    run.font.size = Pt(10)


def add_visual(doc, path, caption):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(path), width=Inches(6.2))
    p = doc.add_paragraph(caption, style="Caption")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER


def add_failures(doc, archive, paired):
    detail_path = archive / "details.json"
    if not detail_path.is_file():
        return
    details = json.loads(detail_path.read_text(encoding="utf-8"))
    rows = list(csv.DictReader((archive / "case-scores.csv").open(encoding="utf-8-sig")))
    priority = {"audited": 0, "mini": 1, "original": 2}
    options = sorted((row for row in rows if row["case"] in paired and row["delivery_pass"] == "0"),
                     key=lambda row: (priority[row["arm"]], -int(row["incorrect"]), -int(row["insufficient"])))
    best_audited = next((row for row in options if row["arm"] == "audited"), None)
    if best_audited:
        other = next((row for row in options if row["arm"] == "mini" and row["case"] != best_audited["case"]), None)
        chosen = [best_audited] + ([other] if other else [])
        options = chosen + [row for row in options if row not in chosen]
    mixed_result = details.get("audited/nano-resume", {})
    if "nano-resume" in paired and mixed_result.get("primary", {}).get("effective_layers", {}).get("status") == "conflicting_or_wrong_value":
        repair_trace = json.loads((archive / "audited/nano-resume/trace.json").read_text(encoding="utf-8"))
        repair = repair_trace.get("document_audit", {}).get("runbook", {}).get("rechecked", {}).get("configuration", {})
        if repair.get("status") == "supported":
            doc.add_heading("nano-resume（证据核验版）", level=2)
            doc.add_paragraph("初稿写明命令行把全局变量 n_layer 设为 2，却未解释检查点恢复会怎样影响实际构造。"
                              "对照 configurator.py 第 40 至 47 行、train.py 第 158 至 170 行和任务附带的检查点元数据，"
                              "可以确认恢复分支把用于构造 GPT 的层数覆盖为 4。运行指南在补查后补上了覆盖关系，"
                              "但结构化事实仍保留 2，因而有效层数与整题交付都未通过。"
                              "这个例子表明，修正说明文字和改正供其他产物复用的事实是两个验收条件。")
            doc.add_paragraph("复盘路径为 runs/topic6/audited/nano-resume/trace.json，核对"
                              " document_audit.runbook、当前 config 及评测结果中的 effective_layers。", style="Caption")
            options = [row for row in options if row["arm"] == "mini" and row["case"] != "nano-resume"] + options
    used_cases = {"nano-resume"} if 'repair' in locals() and repair.get("status") == "supported" else set()
    for row in options:
        case, group = row["case"], row["arm"]
        if case in used_cases:
            continue
        used_cases.add(case)
        key = f"{group}/{case}"
        grade = details[key]
        trace = json.loads((archive / key / "trace.json").read_text(encoding="utf-8"))
        missing = [name for name, ok in grade["documents"].items() if not ok]
        audit = trace.get("document_audit", {})
        unresolved = [f"{kind}/{item}" for kind, outcome in audit.items() for item in outcome["unresolved"]]
        decisions = [(field, item) for field, item in grade["primary"].items() if item["status"] != "supported"]
        doc.add_heading(f"{case}（{GROUPS[group]}）", level=2)
        if decisions:
            field, item = decisions[0]
            references = [trace["evidence"][ref] for submission in item["submissions"].values()
                          for ref in submission.get("refs", []) if ref in trace["evidence"]
                          and trace["evidence"][ref]["kind"] == "source"]
            excerpt = "、".join(dict.fromkeys(f"{ref['path']} 第 {ref['start']} 至 {ref['end']} 行"
                                             for ref in references[:3]))
            proof = f"该结论引用了{excerpt}。" if excerpt else "该行为没有可供评分的源码引用。"
            doc.add_paragraph(f"该例考查「{grade['purpose']}」。主要字段 {field} 的评分为"
                              f"「{STATUS.get(item['status'], item['status'])}」。{proof}"
                              f"这项失败发生在对目标路径的事实交付环节，最终原交付判定为未通过。")
        elif not grade["correct_entry"]:
            doc.add_paragraph("运行轨迹没有得到通过验收的入口，入口错误使整题判为失败。")
        else:
            doc.add_paragraph("主要行为通过了源码证据检查，但文档交付未达到任务通过条件。")
        if trace.get("status") == "budget_exhausted":
            requests = json.loads((archive / key / "requests.json").read_text(encoding="utf-8"))
            reads = sum(action.get("tool") in {"read_file", "search"} for event in trace["events"]
                        if event["type"] == "baseline_tools" for action in event["actions"])
            explanation = f"本例在预算耗尽时结束，记录 {len(requests)} 次模型请求。"
            if reads:
                explanation += f"基线动作记录中有 {reads} 次阅读或检索动作，说明继续获取上下文占用了交付预算。"
            doc.add_paragraph(explanation)
        if missing or unresolved:
            extra = "、".join(missing) if missing else "三份文字文档和图文件已记录"
            pending = f"。核验后保留的待核实位置包括{'、'.join(unresolved[:4])}" if unresolved else ""
            doc.add_paragraph(f"产物检查记录为{extra}{pending}。可沿逐例评分表与轨迹查看提交和补查。")
        doc.add_paragraph(f"复盘路径为 runs/topic6/{key}/trace.json。", style="Caption")
        if len(used_cases) == 2:
            break


def add_delivery_example(doc, archive, paired):
    for case in ("pyg-gdc", "vision-ema-eval", *paired):
        for group in ("audited", "original", "mini"):
            case_dir = archive / group / case
            graph = case_dir / "architecture.mmd"
            guide = case_dir / "runbook.md"
            if not graph.is_file() or not guide.is_file():
                continue
            edges = [line.strip() for line in graph.read_text(encoding="utf-8").splitlines() if "-->" in line]
            commands = [line.strip() for line in guide.read_text(encoding="utf-8").splitlines() if line.strip().startswith("argv ")]
            if not edges or not commands:
                continue
            doc.add_heading("实际交付示例", 2)
            doc.add_paragraph(f"{case} 的{GROUPS[group]}输出包含目标命令及有向模块关系。运行指南保留参数顺序和验证级别。"
                              "图边对应的事实编号、源码位置与语句见原 Mermaid 文件中的注释。")
            for item in (commands[0], *edges[:2]):
                p = doc.add_paragraph(item)
                p.runs[0].font.name = "Consolas"
                p.runs[0].font.size = Pt(9)
            doc.add_paragraph(f"样例位置为 runs/topic6/{group}/{case}/。", style="Caption")
            return

def build(args):
    archive = args.archive
    path = archive / "summary.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"paired_cases": [], "arms": {}}
    count = len(data["paired_cases"])
    if count != 15 and not args.draft:
        raise SystemExit(f"正式报告需要全部 15 个配对任务，目前 {count}。")
    doc = Document()
    sec = doc.sections[0]
    sec.top_margin = sec.bottom_margin = sec.left_margin = sec.right_margin = Inches(1.0)
    for name in ("Normal", "Title", "Subtitle", "Heading 1", "Heading 2", "Caption"):
        style = doc.styles[name]
        style.font.name = "Times New Roman"
        style.element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "宋体")
        style.font.size = Pt({"Title": 18, "Heading 1": 15, "Heading 2": 12, "Caption": 10}.get(name, 12))
        style.font.color.rgb = RGBColor.from_string("161616")
    for border in doc.styles["Title"].element.xpath("./w:pPr/w:pBdr/w:bottom"):
        border.set(qn("w:val"), "nil")
    doc.styles["Normal"].paragraph_format.space_after = Pt(6)
    doc.styles["Normal"].paragraph_format.line_spacing = 1.1
    doc.styles["Caption"].paragraph_format.space_after = Pt(7)
    footer = sec.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    page = OxmlElement("w:fldSimple")
    page.set(qn("w:instr"), "PAGE")
    footer._p.append(page)
    doc.add_paragraph("科研项目代码理解与文档生成 Agent", style="Title")
    label = "《模式识别与计算机视觉》个人技术报告"
    if args.draft:
        label += "（草稿）"
    doc.add_paragraph(label, style="Subtitle")
    if args.name and args.student:
        doc.add_paragraph(f"{args.name}    学号 {args.student}")
    doc.add_heading("摘要", 1)
    if count:
        s = data["arms"]
        doc.add_paragraph(f"Scitrail-Agent 从科研代码仓库追踪指定实验并生成四类文档。"
                          f"本文在 {count} 个配对任务上使用同一开源模型比较外部基线、"
                          f"原全小版和证据核验版。按原交付口径，三组各通过 "
                          f"{s['mini']['delivery_pass']}、{s['original']['delivery_pass']} 和 "
                          f"{s['audited']['delivery_pass']} 例。报告同时记录证据、产物质量与开销。")
    else:
        doc.add_paragraph("Scitrail-Agent 从科研代码仓库追踪指定实验并生成四类文档。"
                          "本稿记录基线适配、个人改进和统一实验设计。正式结果将在配对实验校验后写入。")

    with TemporaryDirectory() as temp:
        folder = Path(temp)
        for heading, paragraphs in BODY.items():
            if heading == "局限与复现":
                continue
            doc.add_heading(heading, 1)
            for paragraph in paragraphs:
                doc.add_paragraph(paragraph)
            if heading == "系统结构与个人改进":
                figure = folder / "flow.png"
                draw_flow(figure)
                add_visual(doc, figure, "图 1　Scitrail-Agent 调研、文档生成与证据反馈")
        doc.add_heading("结果与失败分析", 1)
        arms = data["arms"]
        if arms:
            figure = folder / "comparison.png"
            draw_comparison(figure, arms)
            add_visual(doc, figure, "图 2　配对任务的交付结果和平均模型开销")
            table(doc, "表 1　源码证据、成功率与运行耗时", ("条件", "主要行为", "原交付", "严格交付", "均时（秒）"),
                  [(GROUPS[key], f"{v['supported']}/{v['behaviors']}", f"{v['delivery_pass']}/{count}",
                    f"{v['four_artifact_pass']}/{count}", f"{v['mean_seconds']:.0f}")
                   for key, v in arms.items()])
            table(doc, "表 2　四类产物通过数量、方法核对与总调用次数", ("条件", "说明", "指南", "模块图", "解释", "方法证据", "调用"),
                  [(GROUPS[key], v["overview"], v["runbook"], v["architecture"], v["code_notes"],
                    f"{v['method_supported']}/{v['method_total']}", v["calls"]) for key, v in arms.items()])
            b, c = arms["original"], arms["audited"]
            change = c["delivery_pass"] - b["delivery_pass"]
            tb, tc = b["input_tokens"] + b["output_tokens"], c["input_tokens"] + c["output_tokens"]
            doc.add_paragraph(f"核验组相对原全小组的原交付通过数变化为 {change:+d} 例，"
                              f"严格交付变化为 {c['four_artifact_pass'] - b['four_artifact_pass']:+d} 例。"
                              f"两组总 Token 分别为 {tc:,} 和 {tb:,}，差为 {tc-tb:+,}。"
                              f"核验组记录 {c['pending_sections']} 个待核实段落。"
                              "这组比较同时反映补查收益、输出保守程度与新增调用的代价。")
            case_rows = list(csv.DictReader((archive / "case-scores.csv").open(encoding="utf-8-sig")))
            successes = {key: {row["case"] for row in case_rows if row["arm"] == key
                               and row["case"] in data["paired_cases"] and row["delivery_pass"] == "1"}
                         for key in GROUPS}
            comparisons = [(GROUPS[key], len(successes[key] & successes["audited"]),
                            len(successes[key] - successes["audited"]), len(successes["audited"] - successes[key]))
                           for key in ("mini", "original")]
            table(doc, "表 3　同例交付变化", ("与核验版配对比较", "两组均通过", "仅对照组通过", "仅核验版通过"), comparisons)
            audited_traces = [json.loads((archive / "audited" / case / "trace.json").read_text(encoding="utf-8"))
                              for case in data["paired_cases"]]
            repairs = [item for trace in audited_traces for item in trace.get("document_audit", {}).values()]
            supported_repairs = sum(outcome.get("status") == "supported"
                                    for item in repairs for outcome in item["rechecked"].values())
            rejected_edges = sum(len(trace.get("document_audit", {}).get("architecture", {}).get("unresolved", []))
                                 for trace in audited_traces)
            audit_calls = sum(call["role"] in {"document_audit", "document_repair"}
                              for trace in audited_traces for call in trace["calls"])
            doc.add_paragraph(f"运行日志中可见 {audit_calls} 次专门的文档核验或修复调用，"
                              f"{supported_repairs} 个局部修改获得核验器复核支持，"
                              f"{rejected_edges} 条图边因证据未决被撤下。"
                              "这些是核验过程计数，分别反映修改、保留或撤回行为，不能代替固定源码评分。")
            add_delivery_example(doc, archive, data["paired_cases"])
            add_failures(doc, archive, data["paired_cases"])
        else:
            doc.add_paragraph("正式批跑结束后，评分器生成逐例表、两种交付口径和质量与开销对比。")
        doc.add_heading("局限与复现", 1)
        for paragraph in BODY["局限与复现"]:
            doc.add_paragraph(paragraph)
        doc.add_heading("资料与代码来源", 1)
        for item in [
            "Scitrail-MAS 原项目和固定源码实现。https://github.com/sp1kew1ck/scitrail-mas",
            "mini-SWE-agent 3.1.0。https://github.com/SWE-agent/mini-swe-agent/tree/v3.1.0",
            "OpenHands 项目。https://github.com/OpenHands/OpenHands",
            "Aider 项目。https://github.com/Aider-AI/aider",
            "Qwen3.8-27B 模型卡与 Apache 2.0 许可证。https://huggingface.co/Qwen/Qwen3.8-27B",
            "任务级上游源码提交、方法论文链接与观察说明见 bench/course-v3.json。",
        ]:
            doc.add_paragraph(item)
        han = len(re.findall(r"[\u4e00-\u9fff]", "\n".join(paragraph.text for paragraph in doc.paragraphs)))
        if han < 2000:
            raise ValueError(f"中文报告正文不足 2000 字（当前 {han} 个汉字）。")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        doc.core_properties.title = "科研项目代码理解与文档生成 Agent"
        doc.core_properties.author = args.name or "Scitrail-Agent"
        doc.save(args.out)
    print(f"Word report saved ({han} Chinese characters, {count} paired tasks).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--name")
    parser.add_argument("--student")
    parser.add_argument("--draft", action="store_true")
    build(parser.parse_args())
