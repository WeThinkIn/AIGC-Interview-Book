# 1505. 最多 K 次交换相邻数位后得到的最小整数

[力扣中国站原题](https://leetcode.cn/problems/minimum-possible-integer-after-at-most-k-adjacent-swaps-on-digits/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

至多做 k 次相邻数位交换，求可获得的最小数字串。

## 按最小可达数位贪心并用树状数组计费

每个数字保存尚未选取的原始位置队列。按零到九尝试把最早的同值数位移到剩余串首，其成本等于前方还没被取出的数位数。

## 为什么成立

某一数位要移到首位必须跨过其前面的所有剩余数位，直接向左移动正好达到下界。固定最小可达数字最优，选择同值的最早一份不会多花交换次数。

## Python 3 实现

```python
from collections import deque


class Solution:
    def minInteger(self, num, k):
        n = len(num)
        at = [deque() for _ in range(10)]
        for i, x in enumerate(num, 1):
            at[int(x)].append(i)
        bit = [0] * (n + 1)
        alive = bytearray([1]) * (n + 1)
        out = []
        for _ in range(n):
            if not k:
                break
            for q in at:
                if not q:
                    continue
                p = q[0]
                cost = p - 1
                j = p - 1
                while j:
                    cost -= bit[j]
                    j -= j & -j
                if cost <= k:
                    out.append(num[p - 1])
                    alive[p] = 0
                    k -= cost
                    q.popleft()
                    while p <= n:
                        bit[p] += 1
                        p += p & -p
                    break
        return "".join(out) + "".join(x for i, x in enumerate(num, 1) if alive[i])
```

时间为 O(10n log n)，辅助空间为 O(n)。

## 边界与验证

移动产生的前导零也要保留。预算耗尽时剩下的数字按原次序拼回。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 树状数组 · 线段树 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
