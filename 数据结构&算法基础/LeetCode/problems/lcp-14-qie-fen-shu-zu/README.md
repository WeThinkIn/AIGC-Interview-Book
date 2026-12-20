# LCP 14. 切分数组

[力扣中国站原题](https://leetcode.cn/problems/qie-fen-shu-zu/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

把数组切成最少的非空连续段，每段首尾两数的最大公约数要大于 1。

## 按质因子保存每类左端点的最低代价

筛出每个合数的最小质因子。扫描到 x 时，先把此前的最少段数登记到 x 的各个质因子名下，代表把当前位置当作新段左端点。再取这些记录的最小值加一作为当前答案。

## 为什么成立

两数的最大公约数大于 1，当且仅当它们共享某个质因子。只要末段选定共享的那个因子，同类左端点中所需段数最少的前缀一定最优。

## Python 3 实现

```python
from math import isqrt


class Solution:
    def splitArray(self, nums: list[int]) -> int:
        if len(nums) == 1:
            return 1
        bound = max(nums)
        prime = [0] * (bound + 1)
        for p in range(2, isqrt(bound) + 1):
            if prime[p] == 0:
                for i in range(p * p, bound + 1, p):
                    if not prime[i]:
                        prime[i] = p
        best = {}
        count = 0
        for x in nums:
            new_count = count + 1
            while x > 1:
                p = prime[x] or x
                old = best.get(p, count)
                if count < old:
                    old = count
                best[p] = old
                new_count = min(new_count, old + 1)
                while x % p == 0:
                    x //= p
            count = new_count
        return count
```

时间为 O(U log log U + n log U)，U 为最大值，辅助空间为 O(U)。

## 边界与验证

登记时用进入当前位置之前的段数，不能在处理第二个质因子时读到已经更新过的当前答案。单个元素也可以独立成段。

本地通过 2 组公开输入和 241 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 数学 · 动态规划 · 数论

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
