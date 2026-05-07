from abc import ABC, abstractmethod
from typing import Callable, List, Optional, Tuple, Union

from swift.llm.infer.protocol import ChatCompletionResponseChoice, RolloutResponseChoice
from swift.llm.template import RolloutInferRequest, Template
import re
from .call_api import call_api

class MultiTurnScheduler(ABC):

    def __init__(self, max_turns: Optional[int] = None, *args, **kwargs):
        self.max_turns = max_turns

    @abstractmethod
    def step(self, infer_request: RolloutInferRequest, result: RolloutResponseChoice,
             current_turn: int) -> RolloutInferRequest:
        pass

    def check_finished(self, infer_request: RolloutInferRequest, result: RolloutResponseChoice,
                       current_turn: int) -> bool:
        if result.finish_reason == 'length':
            return True
        if self.max_turns and current_turn >= self.max_turns:
            return True

        return False


class MathTipsScheduler(MultiTurnScheduler):
    from .orm import MathAccuracy
    tips_prompt = 'But wait... It seems I made a mistake,'
    acc_func = MathAccuracy()

    def check_finished(self, infer_request: RolloutInferRequest, result: RolloutResponseChoice,
                       current_turn: int) -> bool:
        last_completion = infer_request.messages[-1]['content']
        # we only give tips once
        import pdb;pdb.set_trace()
        if self.tips_prompt in last_completion:
            return True
        solution = infer_request.data_dict['solution']

        acc = self.acc_func([last_completion], [solution])[0]
        if acc == 1:
            return True

        return super().check_finished(infer_request, result, current_turn)

    def step(self, infer_request: RolloutInferRequest, result: RolloutResponseChoice,
             current_turn: int) -> RolloutInferRequest:
        completion = result.message.content
        if '<answer>' in completion:
            completion = completion[:completion.index('<answer>')]
        if '</think>' in completion:
            completion = completion[:completion.index('</think>')]
        completion += self.tips_prompt
        if infer_request.messages[-1]['role'] == 'assistant':
            if not infer_request.messages[-1]['content']:
                # Multi-turn continuation: pop the dummy input we add in last turn
                infer_request.messages.pop(-1)
            infer_request.messages[-1]['content'] = completion
        else:
            infer_request.messages.append({'role': 'assistant', 'content': completion})

        return infer_request


class MathTipsMultiTurnScheduler(MultiTurnScheduler):
    from .orm import MathAccuracy
    tips_prompt = 'The answer is not correct, It seems You made a mistake, you need to recheck very carefully.'
    acc_func = MathAccuracy()

    def check_finished(self, infer_request: RolloutInferRequest, result: RolloutResponseChoice,
                       current_turn: int) -> bool:

        last_query = infer_request.messages[-2]['content']
        # we only give tips once
        if self.tips_prompt in last_query:
            return True

        completion = result.message.content
        solution = infer_request.data_dict['solution']
        acc = self.acc_func([completion], [solution])[0]
        if acc == 1:
            return True

        return super().check_finished(infer_request, result, current_turn)

    def step(
        self,
        infer_request: RolloutInferRequest,
        result: RolloutResponseChoice,
        current_turn: int,
    ) -> RolloutInferRequest:
        infer_request.messages.append({'role': 'user', 'content': self.tips_prompt})
        return infer_request

    
class VideoRagScheduler(MultiTurnScheduler):
    
    def check_finished(self, infer_request: RolloutInferRequest, result: RolloutResponseChoice,
                       current_turn: int) -> bool:
        last_completion = infer_request.messages[-1]['content']
        if '</answer>' in last_completion:
            return True
        return super().check_finished(infer_request, result, current_turn)

    def step(self, infer_request: RolloutInferRequest, result: RolloutResponseChoice,
             current_turn: int) -> RolloutInferRequest:
        # completion = result.message.content
        completion = result.message.content.rstrip()
        infer_content = infer_request.messages[-1]['content'].rstrip()
        search_pattern = r"<search>(.*?)</search>"
        answer_pattern = r"<answer>(.*?)</answer>"
        query = re.findall(search_pattern, completion, re.DOTALL| re.MULTILINE)
        answer = re.findall(answer_pattern, completion, re.DOTALL| re.MULTILINE)
        if answer:
            infer_content = infer_content[:infer_content.index('</answer>')+9]
            completion = completion[:completion.index('</answer>')+9]
        elif query:
            infer_content = infer_content[:infer_content.rindex('</search>')+9]
            completion = completion[:completion.rindex('</search>')+9]
            
            rag_result = call_api(','.join(query[-1].split()))

            infer_content += f'<result>以下是检索到最相关的几个文档内容:{rag_result}</result>'
            completion += f'<result>以下是检索到最相关的几个文档内容:{rag_result}</result>'
        if infer_request.messages[-1]['role'] == 'assistant':
            if not infer_request.messages[-1]['content']:
                # Multi-turn continuation: pop the dummy input we add in last turn
                infer_request.messages.pop(-1)
            infer_request.messages[-1]['content'] = infer_content
            infer_request.messages[-2]['content'] += completion
        else:
            infer_request.messages.append({'role': 'assistant', 'content': completion})

        return infer_request
    
    
multi_turns = {
    'math_tip_trick': MathTipsScheduler,
    'math_tip_trick_multi_turn': MathTipsMultiTurnScheduler,
    'videorag': VideoRagScheduler,
}
