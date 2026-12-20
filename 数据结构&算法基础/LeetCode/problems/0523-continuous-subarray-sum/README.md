# 523. 连续的子数组和

[力扣中国站原题](https://leetcode.cn/problems/continuous-subarray-sum/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0501-0600.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/continuous-subarray-sum/submissions/764161153/)已核对 105/105 个用例。运行时间 38 ms，击败 **99.63%**，内存 33.9 MB，击败 95.02%。 [查看同语言对比](../../官方判题.md)

判断是否存在长度至少为二且和为 k 的倍数的连续片段。

## 保留每个余数第一次出现的位置

扫描前缀和的余数，保留每种余数的最早位置。若前缀个数超过两倍余数种数，可以直接返回真。

## 为什么成立

两前缀同余则它们之间的片段和能被 k 整除，最早位置给出了当前余数的最大间距。若有 2k+1 个前缀，至少一个余数出现三次，首尾间距必然至少为二。

## Python 3 实现

```python
class Solution:
    def checkSubarraySum(self, nums, k):
        if len(nums) >= 2 * k:
            return True
        seen = {0: -1}
        s = 0
        for i, x in enumerate(nums):
            s = (s + x) % k
            first = seen.setdefault(s, i)
            if i - first >= 2:
                return True
        return False
```

时间为 O(n) 期望，辅助空间为 O(min(n,k))。

## 对照实现 · 延迟一步登记前缀余数

每轮计算当前前缀余数，先查集合，再把上一个前缀余数加入集合。这样无需额外保存每个余数对应的下标。

查询时集合中仅有至少相隔两个元素的旧前缀。余数相同即说明中间这段能被 k 整除，长度条件也自动满足。

时间为 O(n) 期望时间，辅助空间为 O(min(n,k))。空前缀的余数为零，但要等首个元素检查完才可加入，避免把单个零误判为合法答案。

```python
class Solution:
    def checkSubarraySum(self, nums, k):
        seen = set()
        prev = cur = 0
        for v in nums:
            cur = (cur + v) % k
            if cur in seen:
                return True
            seen.add(prev)
            prev = cur
        return False
```

## 边界与验证

空前缀记在下标负一。单个零不能独自构成合法片段。

本地通过 3 组公开输入和 50 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 哈希表 · 数学 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
