# 2011. 执行操作后的变量值

[力扣中国站原题](https://leetcode.cn/problems/final-value-of-variable-after-performing-operations/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

变量初值为零，执行一组自增与自减操作，求最终值。

## 按操作中间的符号统计净变化

每条操作都由三个字符组成，中间的字符直接表示增减方向。统计自增次数，乘二后减去操作总数。

## 为什么成立

若有 p 次自增，总次数为 n，自减就有 n−p 次。最终净变化为 p−(n−p)。

## Python 3 实现

```python
class Solution:
    def finalValueAfterOperations(self, operations):
        return 2 * sum(x[1] == "+" for x in operations) - len(operations)
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

前置和后置运算在这里产生相同的最终效果。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 字符串 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
