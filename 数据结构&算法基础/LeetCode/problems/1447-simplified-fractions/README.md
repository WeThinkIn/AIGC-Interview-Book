# 1447. 最简分数

[力扣中国站原题](https://leetcode.cn/problems/simplified-fractions/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

找出零和一之间、分母不超过 n 的全部最简真分数。

## 枚举分母并保留互质分子

枚举每个分母和严格小于它的正分子，只有最大公因数为一时才写出分数字符串。

## 为什么成立

互质恰好意味着没有可约去的公共因子。最简表示唯一，所以不同枚举不会产生同一个分数。

## Python 3 实现

```python
from math import gcd


class Solution:
    def simplifiedFractions(self, n):
        return [
            f"{a}/{b}" for b in range(2, n + 1) for a in range(1, b) if gcd(a, b) == 1
        ]
```

时间为 O(n² log(n+1))，辅助空间为 O(1)，不含输出。

## 边界与验证

分母为一时没有合法分子。零和一均不在结果范围内。

本地通过 3 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 字符串 · 最大公约数 · 数论

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
