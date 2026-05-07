import json
import random
import os
from typing import Dict, List, Tuple, Optional
import copy

video_name = "ren_shi_jian"

class MultiHopClueGenerator:
    def __init__(self, data_dir: str = "."):
        """
        初始化生成器，加载所有必要的JSON文件
        :param data_dir: JSON文件所在目录（默认当前目录）
        """
        self.data_dir = data_dir
        self.load_data()
        self.build_entity_label_mapping()

    def load_data(self):
        """加载所有依赖的JSON文件"""
        file_paths = {
            "event_label": f"./events/{video_name}/{video_name}_l3_new/event_label_bidirectional.json",
            "event_location": f"./events/{video_name}/{video_name}_l3_new/event_location_bidirectional.json",
            "event_time": f"./events/{video_name}/{video_name}_l3_new/event_time_bidirectional.json",
            "entity_event": f"./events/{video_name}/{video_name}_l3_new/entity_event_graph.json",
            "flattened_events": f"./events/{video_name}/{video_name}_l3_new/flattened_events.json",
            "entity_cooccurrences": f"./events/{video_name}/{video_name}_l3_new/entity_cooccurrences.json",
            "all_characters": f"./events/{video_name}/{video_name}_l3_new/all_characters.json"
        }

        self.data = {}
        for key, filename in file_paths.items():
            path = os.path.join(self.data_dir, filename)
            if not os.path.exists(path):
                raise FileNotFoundError(f"文件不存在：{path}")
            with open(path, "r", encoding="utf-8") as f:
                self.data[key] = json.load(f)

        # 提取人物列表（all_characters的keys）
        self.characters = set(self.data["all_characters"].keys())
        # 所有事件列表（entity_event的event_to_entities的keys）
        self.all_events = list(self.data["entity_event"]["event_to_entities"].keys())

    def build_entity_label_mapping(self):
        """
        步骤0：构建实体-事件标签双向映射
        entity_to_label: {实体: [标签1, 标签2...]}
        label_to_entity: {标签: [实体1, 实体2...]}
        """
        entity_to_label = {}
        label_to_entity = {}

        # 1. 遍历每个实体对应的事件
        entity_events = self.data["entity_event"]["entity_to_events"]
        event_labels = self.data["event_label"]["event_to_label"]

        for entity, events in entity_events.items():
            labels = []
            for event in events:
                # 收集该事件的所有标签（去重）
                if event in event_labels:
                    labels.extend(event_labels[event])
            # 去重并保存
            unique_labels = list(set(labels))
            if unique_labels:
                entity_to_label[entity] = unique_labels
                # 更新label_to_entity
                for label in unique_labels:
                    if label not in label_to_entity:
                        label_to_entity[label] = []
                    if entity not in label_to_entity[label]:
                        label_to_entity[label].append(entity)

        self.entity_label_mapping = {
            "entity_to_label": entity_to_label,
            "label_to_entity": label_to_entity
        }

    def get_event_info(self, event_id: str) -> Tuple[str, List[str]]:
        """
        根据事件ID获取事件摘要和对应的实体列表
        :param event_id: 事件ID（如E1）
        :return: (event_summary, entity_list)
        """
        event_summary = self.data["flattened_events"].get(event_id, {}).get("event_summary", "未知事件")
        entity_list = self.data["entity_event"]["event_to_entities"].get(event_id, [])
        return event_summary, entity_list

    def is_entity_in_event_summary(self, entity: str, event_summary: str) -> bool:
        """判断实体是否存在于事件摘要中"""
        return entity in event_summary

    def select_bridge(self, entity_list: List[str], event_summary: str, is_first_or_last: bool) -> Optional[str]:
        """
        选择桥梁实体（必须是人物，且存在于事件摘要中）
        :param entity_list: 当前事件的实体列表
        :param event_summary: 当前事件的摘要
        :param is_first_or_last: 是否是第一跳或最后一跳
        :return: 选中的桥梁实体，None表示无符合条件的实体
        """
        # 筛选：人物实体 + 存在于事件摘要中
        valid_bridges = [
            ent for ent in entity_list
            if ent in self.characters and self.is_entity_in_event_summary(ent, event_summary)
        ]

        # 校验数量要求
        if is_first_or_last:
            if len(valid_bridges) == 0:
                return None
        else:
            if len(valid_bridges) < 2:  # 非首尾跳需要至少2个（排除前置桥梁后仍有可选）
                return None

        # 随机选择一个
        return random.choice(valid_bridges) if valid_bridges else None

    def select_clues(self, entity_list: List[str], exclude_entities: List[str], num_clue: int, is_last_hop: bool) -> Tuple[List[str], List[str]]:
        """
        选择线索（最后一跳需同时满足线索和答案的数量）
        :param entity_list: 当前事件的实体列表
        :param exclude_entities: 需要排除的实体（桥梁+前置桥梁）
        :param num_clue: 线索数量
        :param is_last_hop: 是否是最后一跳（需要额外留一个作为答案）
        :return: (线索列表, 可选答案)
        """
        # 过滤排除实体，去重
        candidate_clues = list(set(entity_list) - set(exclude_entities))
        random.shuffle(candidate_clues)

        # 最后一跳需要：线索数量 + 1（答案） <= 候选线索数
        required = num_clue + 1 if is_last_hop else num_clue
        if len(candidate_clues) < required:
            return [], None  # 候选不足

        # 抽取线索和答案（最后一跳）
        clues = candidate_clues[:num_clue]
        answer = candidate_clues[num_clue] if is_last_hop else None
        return clues, answer

    def select_next_event(self, current_bridge: str, used_events: List[str]) -> Optional[str]:
        """
        根据当前桥梁实体选择下一跳事件（排除已使用事件）
        :param current_bridge: 当前桥梁实体
        :param used_events: 已使用的事件列表
        :return: 下一跳事件ID，None表示无可用事件
        """
        # 获取该实体对应的所有事件
        candidate_events = self.data["entity_event"]["entity_to_events"].get(current_bridge, [])
        # 排除已使用的事件
        available_events = [e for e in candidate_events if e not in used_events]
        if not available_events:
            return None
        # 随机选择一个
        return random.choice(available_events)

    def generate_one_set(self, num_clue: int, num_hop: int) -> Optional[Dict]:
        """
        生成一个多跳线索集合
        :param num_clue: 每跳线索数量
        :param num_hop: 跳数
        :return: 线索集合字典，None表示生成失败
        """
        if num_hop < 2:
            raise ValueError("跳数num_hop必须大于等于2")
        if num_clue < 1:
            raise ValueError("线索数量num_clue必须大于等于1")

        result = {}
        used_events = []  # 已使用的事件（去重）
        used_entities = []  # 已使用的实体（桥梁、线索、答案去重）
        prev_bridge = None  # 上一跳桥梁

        for hop in range(1, num_hop + 1):
            is_first_hop = (hop == 1)
            is_last_hop = (hop == num_hop)
            is_mid_hop = not is_first_hop and not is_last_hop

            # -------------------------- 步骤1：选择当前跳事件 --------------------------
            if is_first_hop:
                # 第一跳：从所有事件中随机选（排除已使用）
                available_events = [e for e in self.all_events if e not in used_events]
                if not available_events:
                    return None
                current_event = random.choice(available_events)
            else:
                # 非第一跳：根据上一跳桥梁选择下一跳事件
                current_event = self.select_next_event(prev_bridge, used_events)
                if not current_event:
                    return None

            # 获取事件摘要和实体列表
            event_summary, event_entities = self.get_event_info(current_event)
            used_events.append(current_event)

            # -------------------------- 步骤2：选择桥梁 --------------------------
            # 筛选人物实体（已过滤摘要存在性）
            bridge = self.select_bridge(event_entities, event_summary, is_first_or_last=is_first_hop or is_last_hop)
            if not bridge:
                return None
            # 检查桥梁是否已使用（去重）
            if bridge in used_entities:
                return None
            used_entities.append(bridge)

            # -------------------------- 步骤3：选择线索和答案（最后一跳） --------------------------
            # 排除的实体：桥梁 + 前置桥梁（非第一跳）
            exclude_entities = [bridge]
            if not is_first_hop:
                exclude_entities.append(prev_bridge)
                # 校验前置桥梁是否在当前事件实体中且在摘要中
                if prev_bridge not in event_entities or not self.is_entity_in_event_summary(prev_bridge, event_summary):
                    return None

            # 选择线索和答案
            clues, answer = self.select_clues(event_entities, exclude_entities, num_clue, is_last_hop)
            if not clues:  # 线索不足
                return None
            # 检查线索是否已使用（去重）
            if any(clue in used_entities for clue in clues):
                return None
            used_entities.extend(clues)
            # 检查答案是否已使用（最后一跳）
            if is_last_hop and (not answer or answer in used_entities):
                return None
            if is_last_hop:
                used_entities.append(answer)
                if answer not in event_summary:
                    return None

            # -------------------------- 步骤4：选择事件标签 --------------------------
            event_labels = self.data["event_label"]["event_to_label"].get(current_event, [])
            if not event_labels:
                return None
            current_label = random.choice(event_labels)

            # -------------------------- 构建当前跳数据 --------------------------
            hop_key = f"第{hop}跳"
            hop_data = {
                "事件{}".format(hop): {current_event: event_summary},
                "标签{}".format(hop): current_label,
                "线索{}".format(hop): "||".join(clues),  # 线索用分号分隔
                "所有候选实体": event_entities.copy()
            }

            # 补充前置桥梁（非第一跳）
            if not is_first_hop:
                hop_data["前置桥梁"] = prev_bridge

            # 补充桥梁（非最后一跳）
            if not is_last_hop:
                hop_data["桥梁{}".format(hop)] = bridge

            # 补充答案（最后一跳）
            if is_last_hop:
                hop_data["答案"] = answer

            result[hop_key] = hop_data
            prev_bridge = bridge  # 更新前置桥梁

        return result

    def generate(self, num_clue: int, num_hop: int, num_generate: int) -> Dict:
        """
        生成指定数量的多跳线索集合（去重）
        :param num_clue: 每跳线索数量
        :param num_hop: 跳数
        :param num_generate: 生成集合数量
        :return: 最终结果字典
        """
        final_result = {}
        used_signatures = set()  # 用于去重的签名集合

        while len(final_result) < num_generate:
            # 生成一个集合
            one_set = self.generate_one_set(num_clue, num_hop)
            if not one_set:
                continue  # 生成失败，跳过

            # 生成去重签名：[事件1, 桥梁1, 事件2, 桥梁2, ..., 事件n, 答案]
            signature_parts = []
            for hop in range(1, num_hop + 1):
                hop_key = f"第{hop}跳"
                event_id = list(one_set[hop_key][f"事件{hop}"].keys())[0]
                signature_parts.append(event_id)
                if hop < num_hop:
                    signature_parts.append(one_set[hop_key][f"桥梁{hop}"])
                if hop == num_hop:
                    signature_parts.append(one_set[hop_key]["答案"])
            signature = tuple(signature_parts)

            # 去重判断
            if signature not in used_signatures:
                used_signatures.add(signature)
                final_result[str(len(final_result))] = one_set

        return final_result

def main():
    video_name = "kuang_biao"
    folder_ = f"events/{video_name}/{video_name}_l3_new/results"
    
    print(f"正在处理 {video_name} 的多跳线索生成，保存路径 {folder_}")
    
    while True:
        try:
            num_clue = int(input("请输入每跳线索数量（num_clue）："))
            if num_clue < 1:
                print("线索数量必须大于等于1！")
                continue
            break
        except ValueError:
            print("请输入有效的整数！")

    while True:
        try:
            num_hop = int(input("请输入跳数（num_hop）："))
            if num_hop < 2:
                print("跳数必须大于等于2！")
                continue
            break
        except ValueError:
            print("请输入有效的整数！")

    while True:
        try:
            num_generate = int(input("请输入生成集合数量（num_generate）："))
            if num_generate < 1:
                print("生成数量必须大于等于1！")
                continue
            break
        except ValueError:
            print("请输入有效的整数！")

    # 初始化生成器
    generator = MultiHopClueGenerator()

    # 生成结果
    print(f"\n开始生成 {num_generate} 个 {num_hop} 跳线索集合（每跳 {num_clue} 条线索）...")
    result = generator.generate(num_clue, num_hop, num_generate)

    # 保存结果到JSON文件
    output_filename = f"{folder_}/multi_hop_clue_sets_{num_hop}hop_{num_clue}clue_{num_generate}set.json"
    with open(output_filename, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"\n生成完成！结果已保存到：{output_filename}")
    print(f"共生成 {len(result)} 个不重复的线索集合")

if __name__ == "__main__":
    main()