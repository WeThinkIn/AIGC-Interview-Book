# 2305. 公平分发饼干

[力扣中国站原题](https://leetcode.cn/problems/fair-distribution-of-cookies/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

整袋饼干不能拆开，分给 k 个孩子，使拿到饼干最多的孩子所得数量尽可能小。

## 按袋子从大到小搜索，合并等负载分支

先用每次交给当前最少者的分法得到一个可行上界。按袋子降序搜索，已有数量相同的孩子只尝试一个，超过当前最好结果的分支立即放弃。

## 为什么成立

同负载的孩子交换名字不影响任何未来方案。继续分配不会降低当前最大值，故剪去无法改善上界的分支是安全的。最大单袋和平均数向上取整共同给出不可突破的下界。

## Python 3 实现

```python
class Solution:
    def distributeCookies(self, cookies, k):
        cookies.sort(reverse=True)
        total = sum(cookies)
        lo = max(cookies[0], (total + k - 1) // k)
        loads = [0] * k
        for x in cookies:
            i = loads.index(min(loads))
            loads[i] += x
        best = max(loads)
        loads = [0] * k

        def search(i, peak):
            nonlocal best
            if best == lo:
                return
            if i == len(cookies):
                best = peak
                return
            seen = set()
            for j, old in enumerate(loads):
                if old in seen:
                    continue
                seen.add(old)
                nxt = old + cookies[i]
                if nxt < best:
                    loads[j] = nxt
                    search(i + 1, max(peak, nxt))
                    loads[j] = old

        search(0, 0)
        return best
```

时间为 O(kⁿ⁺¹) 保守上界，n 为袋数，辅助空间为 O(nk)。

## 边界与验证

刚好达到下界时可立即结束。每次回溯都要恢复孩子之前的数量，避免不同分配互相影响。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 动态规划 · 回溯

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
