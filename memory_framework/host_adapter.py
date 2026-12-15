"""No sender, scheduler or QQ transport imports. Accept any host's existing scoped bridge."""
from .pending import PendingFollowup
from .pending_model import PendingModel


class PendingActions:
    def __init__(self, bridge, ask, *, language="zh", civil_timezone=None):
        self.flow=PendingFollowup(bridge,PendingModel(ask,language=language,civil_timezone=civil_timezone))

    async def observe(self, scope, user_message_id):
        return await self.flow.observe(scope,user_message_id)

    async def consider(self, scope, opportunity_id, *, now=None):
        """Return an opaque draft, or None. The host owns creation and permission for the opportunity."""
        return await self.flow.prepare(scope,opportunity_id,now=now)

    def ready(self, scope, draft, *, permitted, now=None):
        return self.flow.validate_delivery(scope,draft,permitted=permitted,now=now)
