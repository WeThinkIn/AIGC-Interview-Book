# 991. 坏了的计算器

[力扣中国站原题](https://leetcode.cn/problems/broken-calculator/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

计算器每次可把当前数乘二或减一，求变成目标数的最少步骤。

## 从目标倒推加一与折半

倒过来看允许加一和对偶数折半。目标仍大于初值时，奇数先加一，偶数直接折半，最后补上差值。

## 为什么成立

奇数无法直接折半。对偶数先增加两次再折半，与先折半再加一结果相同却多用一步，故能折半时无需等待。

## Python 3 实现

```python
class Solution:
    def brokenCalc(self, startValue, target):
        steps = 0
        while target > startValue:
            if target % 2:
                target += 1
            else:
                target //= 2
            steps += 1
        return steps + startValue - target
```

时间为 O(log(target+1))，辅助空间为 O(1)。

## 边界与验证

倒推到不超过初值后，只需连续加一，因为再折半只会增大差距。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
