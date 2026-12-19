"""Session state machine shared by live and simulated transports."""
from dataclasses import dataclass,field
from policy import next_action,continuation

@dataclass
class Session:
    thread_id:str
    limits:dict
    started_monotonic:float
    turn_id:str|None=None
    tokens:int=0
    no_progress_turns:int=0
    last_candidate_count:int=0
    completed_turns:int=0
    stop_reason:str|None=None
    history:list=field(default_factory=list)

    def update_usage(self,total):
        # Protocol uses a thread-cumulative total. Never sum per-turn totals.
        used=max(0,total.get('inputTokens',0)-total.get('cachedInputTokens',0))+total.get('outputTokens',0)
        self.tokens=max(self.tokens,used)

    def decide(self,now,queue_seconds,turn_status=None):
        wall=max(0,now-self.started_monotonic);active=max(0,wall-queue_seconds)
        action=next_action(active_seconds=active,tokens=self.tokens,wall_seconds=wall,limits=self.limits,no_progress_turns=self.no_progress_turns,turn_status=turn_status)
        return action,active,wall

    def finish_turn(self,now,queue_seconds,candidate_count,turn_status):
        self.completed_turns+=1
        self.no_progress_turns=self.no_progress_turns+1 if candidate_count<=self.last_candidate_count else 0
        self.last_candidate_count=candidate_count
        action,active,wall=self.decide(now,queue_seconds,turn_status)
        self.history.append({'thread_id':self.thread_id,'turn_id':self.turn_id,'turn_number':self.completed_turns,'action':action,'tokens':self.tokens,'active_seconds':active,'wall_seconds':wall,'candidate_count':candidate_count})
        if action!='continue_same_session':self.stop_reason=self.stop_reason or action
        return action,continuation(active,self.tokens,self.limits) if action=='continue_same_session' else None
