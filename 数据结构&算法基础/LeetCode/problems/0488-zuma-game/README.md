# 488. 祖玛游戏

[力扣中国站原题](https://leetcode.cn/problems/zuma-game/) · 困难 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0401-0500.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/zuma-game/submissions/764160533/)已核对 57/57 个用例。运行时间 326 ms，击败 **43.00%**，内存 40.2 MB，击败 23.00%。 [查看同语言对比](../../官方判题.md)

每次插入一个球，连续三个及以上同色球会消失并引发连锁消除，求清空球列的最少插入数。

## 记忆搜索并保留拆对插入

把稳定的球列和排序后的剩余手牌作为状态。尝试把球加入同色连续段，或插到相邻的两个相同球之间阻断过早消除。每次完整模拟连锁变化，再递归求最小步数。

## 为什么成立

同色段内部和两端加入同色球会得到相同结果。孤立插入若既未接触同色球又未拆开相邻同色球，可以推迟到首次与同色球接触或需要阻断合并时再做。保留拆对情形才能涵盖需要延后消除的方案。

## Python 3 实现

```python
from functools import lru_cache
import re


class Solution:
    def findMinStep(self, board, hand):
        pattern = re.compile(r"(.)\1{2,}")

        def shrink(text):
            while True:
                short = pattern.sub("", text)
                if short == text:
                    return text
                text = short

        @lru_cache(None)
        def solve(text, bag):
            if not text:
                return 0
            if not bag or any(text.count(c) + bag.count(c) < 3 for c in set(text)):
                return 6
            best = 6
            for j, c in enumerate(bag):
                if j and c == bag[j - 1]:
                    continue
                rest = bag[:j] + bag[j + 1 :]
                for i, ch in enumerate(text):
                    if i and text[i - 1] == c:
                        continue
                    if ch == c or (i and text[i - 1] == ch):
                        after = shrink(text[:i] + c + text[i:])
                        best = min(best, 1 + solve(after, rest))
            return best

        ans = solve(board, "".join(sorted(hand)))
        return ans if ans <= len(hand) else -1
```

时间为 最坏 O((h(n+h))ʰ·(n+h)²)，h 为手牌数，辅助空间为 O(S(n+h))，S 为缓存状态数。

## 对照实现 · 在插入点两侧局部消除并按颜色下界剪枝

保留同色段前插入和用不同色拆对这两类位置。形成三连时只在缺口两侧向外合并。若某颜色的球不够凑齐三颗就提前停止，否则累计至少还需补的球数。

原盘没有待消除的三连，新三连只能出现在插入点或消除后的接缝。插入同色段内部可等价移到段首，不相邻也不拆对的孤立插入可延迟到与同色相遇时。各颜色必须补足的缺口之和是下界，命中后无须继续枚举。

时间为 O(S·h·b²)，S 为访问状态数，h 为手球数，b 为最大棋盘长度，辅助空间为 O(S·(b+h))。即使插入后不能立即消除，也要保留拆开同色对的选择。手里同色球按排序去重。

```python
from functools import lru_cache


class Solution:
    def findMinStep(self, board, hand):
        def insert(s, i, c):
            if i and s[i - 1] == c:
                return None
            if s[i] != c:
                if not i or s[i] != s[i - 1]:
                    return None
                return s[:i] + c + s[i:]
            if i + 1 == len(s) or s[i + 1] != c:
                return s[:i] + c + s[i:]
            left, right = i, i + 2
            while left and right < len(s) and s[left - 1] == s[right]:
                ch = s[right]
                a, b = left - 1, right + 1
                while a and s[a - 1] == ch:
                    a -= 1
                while b < len(s) and s[b] == ch:
                    b += 1
                if left - a + b - right < 3:
                    break
                left, right = a, b
            return s[:left] + s[right:]

        @lru_cache(None)
        def solve(s, bag):
            if not s:
                return 0
            if not bag:
                return 6
            need = 0
            for c in set(s):
                missing = 3 - s.count(c)
                if missing > 0:
                    if bag.count(c) < missing:
                        return 6
                    need += missing
            best = 6
            for j, c in enumerate(bag):
                if j and c == bag[j - 1]:
                    continue
                rest = bag[:j] + bag[j + 1 :]
                for i in range(len(s)):
                    after = insert(s, i, c)
                    if after is None:
                        continue
                    best = min(best, 1 + solve(after, rest))
                    if best == need:
                        return best
            return best

        ans = solve(board, "".join(sorted(hand)))
        return ans if ans <= len(hand) else -1
```

## 边界与验证

某颜色在球列和手牌中合计不足三个时不可能清空。手牌最多五个，用六作为无解标记。

本地通过 3 组公开输入和 68 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

栈 · 广度优先搜索 · 记忆化 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
