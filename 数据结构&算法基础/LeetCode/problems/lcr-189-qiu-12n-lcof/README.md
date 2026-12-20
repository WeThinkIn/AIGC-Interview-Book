# LCR 189. 设计机械累加器

[力扣中国站原题](https://leetcode.cn/problems/qiu-12n-lcof/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

在程序中不写显式循环、条件分支和乘除运算，求从一到目标的整数和。

## 用整数区间和内置累加器逐项求和

用 range 表示包含目标值的递增整数区间，再将这个惰性序列交给 sum 做累加。

## 为什么成立

区间左端为一，右端排除 target+1，所以每个应计入的正整数恰好参与一次加法。范围对象不保存所有中间整数。

## Python 3 实现

```python
class Solution:
    def mechanicalAccumulator(self, target):
        return sum(range(1, target + 1))
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

这里依赖 Python 内置累加操作。其内部仍会遍历各项，不能将单行写法解释成常数时间。

本地通过 2 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 递归 · 脑筋急转弯

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
