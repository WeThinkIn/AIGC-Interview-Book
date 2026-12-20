# 2327. 知道秘密的人数

[力扣中国站原题](https://leetcode.cn/problems/number-of-people-aware-of-a-secret/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

每人知道秘密若干天后开始每天告诉一个新人，到期会遗忘，求最后一天仍知晓的人数。

## 滑动维护当天具有分享资格的人数

按首次得知日期记录新增人数。每天让恰好完成等待的人加入分享者，把当天遗忘的人移出，剩余分享人数就是当天新增人数。

## 为什么成立

当天每名合资格者都独立增加一名新人，滑动更新精确覆盖从开始分享至遗忘前一天的所有批次。最终只应汇总距最后一天尚不足遗忘期限的批次。

## Python 3 实现

```python
class Solution:
    def peopleAwareOfSecret(self, n, delay, forget):
        mod = 1000000007
        birth = [0] * n
        birth[0] = 1
        sharing = 0
        for day in range(1, n):
            if day >= delay:
                sharing += birth[day - delay]
            if day >= forget:
                sharing -= birth[day - forget]
            sharing %= mod
            birth[day] = sharing
        return sum(birth[n - forget :]) % mod
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

首日只有一人。遗忘当天不能再分享，也不能计入当天仍然知晓的人数。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

队列 · 动态规划 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
