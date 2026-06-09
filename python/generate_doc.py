# -*- coding: utf-8 -*-
"""生成热力图增强模块论文段落 Word 文档"""

from docx import Document
from docx.shared import Pt, Inches, RGBColor, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

def add_formula(doc, latex_text):
    """在段落中插入公式（无编号）"""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(latex_text)
    run.font.size = Pt(12)
    run.font.name = "Cambria Math"
    return p

def add_normal_para(doc, text, indent=True, bold_first=False):
    """添加正文段落"""
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Cm(0.74)
    p.paragraph_format.line_spacing = 1.5
    run = p.add_run(text)
    run.font.size = Pt(12)
    run.font.name = "宋体"
    run._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
    return p

def add_heading2(doc, text):
    """添加二级标题"""
    h = doc.add_heading(text, level=2)
    for run in h.runs:
        run.font.name = "黑体"
        run._element.rPr.rFonts.set(qn('w:eastAsia'), '黑体')
    return h

def add_heading3(doc, text):
    """添加三级标题"""
    h = doc.add_heading(text, level=3)
    for run in h.runs:
        run.font.name = "黑体"
        run._element.rPr.rFonts.set(qn('w:eastAsia'), '黑体')
    return h

def main():
    doc = Document()

    # 默认字体
    style = doc.styles['Normal']
    font = style.font
    font.name = '宋体'
    font.size = Pt(12)
    style.element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')

    # ============ 标题 ============
    h = doc.add_heading('基于运动热力图引导的暗光自适应增强', level=1)
    for run in h.runs:
        run.font.name = '黑体'
        run._element.rPr.rFonts.set(qn('w:eastAsia'), '黑体')

    # ============ 引言 ============
    add_normal_para(doc,
        '在实际使用场景中，摄像头采集到的图像会受到环境光照条件影响。'
        '当光线不足时，手部边缘与局部细节容易变得模糊，进而影响关键点检测精度，'
        '最终导致手势识别结果不稳定。为提高系统在弱光环境下的适应能力，'
        '本系统在手部检测前增加了低照度图像预处理模块。'
        '该模块采用热力图引导的轻量级像素运算，仅依赖图像的逐像素乘幂、'
        '乘法与高斯平滑操作，无需GPU推理即可实现与手部空间位置联动的自适应增强，'
        '在提升暗光下骨架提取鲁棒性的同时保持了帧率级的实时计算性能。')

    # ============ （一）暗场判定 ============
    add_heading2(doc, '（一）暗场判定')

    add_normal_para(doc,
        '暗场判定采用简单、可实时计算的指标：将输入帧转换到灰度图后求像素值中位数，'
        '与预设阈值比较。对于第 t 帧图像 I_t 属于 R^{H×W×3}：')

    add_formula(doc, 'L_t = median(gray(I_t))')

    add_formula(doc, 'low_light_t = True, 若 L_t < 75; False, 否则')

    add_normal_para(doc,
        '选取中位数而非均值的原因在于，画面中已存在的高光或极暗区域可能拉偏均值，'
        '而中位数更能忠实地反映图像主体亮度水平。'
        '阈值75经实验标定，对应人眼可感知的明显昏暗场景。'
        '该策略仅涉及一次色彩空间转换与一次统计量计算，'
        '与视频流同频率在线执行无明显开销。'
        '仅当 low_light_t = True 时触发后续增强流程；'
        '否则直接将原始帧送入手部关键点检测器，避免正常光照下不必要的图像篡改。')

    # ============ （二）热力图生成 ============
    add_heading2(doc, '（二）热力图生成')

    add_normal_para(doc,
        '增强的核心是生成一张与输入帧等大的单通道权重图 H_t 属于 [0,1]^{H×W}，'
        '用于引导后续逐像素增强强度。热力图的生成取决于上一帧手部关键点的可用性，'
        '分为两种模式：')

    # --- 有上一帧手位 ---
    add_heading3(doc, '1. 有上一帧手位')

    add_normal_para(doc,
        '设上一帧检测到的21个手部关键点归一化坐标为 p_i = (x_i, y_i, z_i), '
        'i = 1,...,21，将其反归一化到像素坐标：')

    add_formula(doc, 'p_i^{px} = ( floor(x_i · W), floor(y_i · H) )')

    add_normal_para(doc,
        '以每个关键点为中心、半径R画实心圆（赋值为1），叠加后形成原始权重图：')

    add_formula(doc, 'H_t^{raw}(u,v) = 1, 若存在 i 使得 ||p_i^{px} - (u,v)|| ≤ R; 否则为0')

    add_normal_para(doc,
        '圆半径R由手部包围盒跨度自适应确定。计算手部关键点在像素空间的横纵跨度：')

    add_formula(doc, 'Δx = max_i(x_i·W) − min_i(x_i·W),  Δy = max_i(y_i·H) − min_i(y_i·H)')

    add_formula(doc, 'S = max(Δx, Δy, 1.0)')

    add_formula(doc, 'R = λ_span · S')

    add_formula(doc, 'R ← clamp(R, R_min, R_max)')

    add_normal_para(doc,
        '其中 R_min = ρ_min · min(H,W)，R_max = ρ_max · min(H,W)。'
        '默认参数 λ_span = 0.42、ρ_min = 0.012、ρ_max = 0.11。')

    # --- 无上一帧手位 ---
    add_heading3(doc, '2. 无上一帧手位（初始状态或手部丢失）')

    add_normal_para(doc,
        '此时以画面中心为原点生成径向渐变权重图，采用四次幂衰减使中心区域保持较高权重，'
        '衰减到边缘时迅速降低：')

    add_formula(doc, 'H_t^{raw}(u,v) = clamp( 1 − ( ||p − c|| / R_fallback )^4, 0, 1 )')

    add_formula(doc, 'c = ( (W−1)/2, (H−1)/2 ),  R_fallback = 0.6 · min(H,W)')

    add_normal_para(doc,
        '四次幂衰减相比线性衰减的优势在于：靠近中心约60%半径范围内的像素权重'
        '仍保持在0.87以上，而靠近边缘时权重迅速跌落，避免了对边缘无关区域的无意义提亮。')

    add_normal_para(doc,
        '无论采用何种模式，最终热力图均经过高斯模糊平滑以消除硬边界：')

    add_formula(doc, 'H_t = GaussianBlur( H_t^{raw}, k_blur, 0 )')

    add_formula(doc, 'k_blur = 2 · floor(R · σ_ratio) + 1')

    add_normal_para(doc,
        '高斯核尺寸 k_blur 与圆半径 R 成正比（σ_ratio = 0.85），'
        '并强制为奇数，确保平滑程度与增强区域尺度相匹配。'
        '最后对热力图做min-max归一化至[0,1]。')

    # ============ （三）Gamma校正与乘性增益 ============
    add_heading2(doc, '（三）Gamma校正与乘性增益')

    add_normal_para(doc,
        '热力图生成后，将其广播为三通道 H_t 属于 [0,1]^{H×W×3}，'
        '对归一化到[0,1]的输入帧 I_t^{norm} 执行两步增强。')

    add_normal_para(doc,
        '第一步：空间自适应Gamma校正。暗区（Gamma < 1）被提亮，亮区（Gamma ≈ 1）保持不变：')

    add_formula(doc, 'γ_t(u,v) = clamp( 1 − α · H_t(u,v), 0.3, 1.0 )')

    add_formula(doc, 'Ĩ_t(u,v) = ( I_t^{norm}(u,v) )^{ γ_t(u,v) }')

    add_normal_para(doc,
        '其中 α = 0.6 控制提亮强度。Gamma的下限0.3防止过度提亮导致噪声放大。')

    add_normal_para(doc, '第二步：乘性增益。在Gamma校正基础上对热力图覆盖区域施加额外的亮度缩放：')

    add_formula(doc, 'boost_t = 1 + min( β_cap, M_t · 2.8 )')

    add_formula(doc, 'G_t(u,v) = 1 + (g − 1) · H_t(u,v) · boost_t')

    add_formula(doc, 'I_t^{enh}(u,v) = Ĩ_t(u,v) · G_t(u,v)')

    add_formula(doc, 'I_t^{out} = clamp( I_t^{enh}, 0, 1 ) × 255')

    add_normal_para(doc,
        '其中 g = 1.8 为基础增益因子，β_cap = 0.22 为运动补偿上限。')

    add_normal_para(doc,
        '运动强度 M_t 由相邻帧关键点中心的归一化位移经指数滑动平均（EMA）平滑得到。'
        '记第t帧的关键点中心为 c_t^{norm} = (1/21) · Σ(x_i, y_i)：')

    add_formula(doc, 'Δ_t = || c_t^{norm} − c_{t−1}^{norm} ||')

    add_formula(doc, 'M_t = 0.7 · M_{t−1} + 0.3 · Δ_t')

    add_normal_para(doc,
        'EMA平滑因子0.7/0.3在响应速度与稳定性之间取得平衡，'
        '使得快速手势能被适度追加强化，而微小幅度的抖动不引入显著波动。'
        '当手部丢失时M_t归零，运动补偿自然关闭。')

    # ============ （四）处理流程总结 ============
    add_heading2(doc, '（四）处理流程总结与模块优势')

    add_normal_para(doc,
        '整个模块在识别服务中以如下顺序嵌入：首先做灰度图中位数判定是否为弱光帧；'
        '若为弱光帧，调用 MotionHeatmapEnhancer.enhance() 生成增强帧及热力图，'
        '否则直接使用原始帧；再将（可能的）增强帧送入MediaPipe进行手部关键点检测；'
        '若检测成功，更新上一帧手位、关键点中心及运动强度，'
        '为下一帧热力图生成提供空间先验。')

    add_normal_para(doc,
        '该模块的核心优势在于：热力图的空间分布与手部检测结果形成闭环——'
        '检测成功时热力图精确覆盖手部区域，检测丢失时热力图退化为中心径向衰减模式，'
        '自然地引导系统从画面中心开始搜寻手部目标，无需额外的目标搜索策略。'
        '全部运算仅涉及像素级乘幂、乘法与高斯平滑，'
        '可在CPU上以帧率速度完成，适合嵌入式设备与多分辨率场景'
        '（720p至4K/8K）的实时部署。')

    # 保存
    out_path = r'd:\desk\毕业设计\fushi\热力图增强模块_论文段落.docx'
    doc.save(out_path)
    print(f'文档已保存到: {out_path}')

if __name__ == '__main__':
    main()
