"""按职责组织节点，对外保留 Deps 和 Nodes 构建接口。"""

from agent.graph.nodes.actor import ActorNode
from agent.graph.nodes.common import Deps
from agent.graph.nodes.ground import GroundNode
from agent.graph.nodes.observe import ObserveNode
from agent.graph.nodes.planning import PlanningNodes
from agent.graph.nodes.summarise import SummariseNode
from agent.graph.nodes.tools import ToolExecutionNode
from agent.tools.langchain import build_langchain_tools


class Nodes:
    """仅装配节点；业务逻辑分别位于各节点模块。"""

    def __init__(self, deps: Deps) -> None:
        deps.tools = build_langchain_tools(deps.registry, deps.ctx, deps.tool_names)
        planning = PlanningNodes(deps)
        self.ground = GroundNode(deps)
        self.plan = planning.plan
        self.replan = planning.replan
        self.act = ActorNode(deps)
        self.tools = ToolExecutionNode(deps)
        self.collect_results = self.tools.collect_results
        self.observe = ObserveNode(deps)
        self.summarise = SummariseNode(deps)


__all__ = ["Deps", "Nodes"]
