# 1441. 用栈操作构建数组

[力扣中国站原题](https://leetcode.cn/problems/build-an-array-with-stack-operations/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

从一开始顺序读整数，给出能在栈中构造指定递增目标的压入与弹出序列。

## 依次压栈并立即弹出缺失整数

依次处理目标值，较小且未要求的输入先压入再弹出，命中目标时压入并保留。

## 为什么成立

每次处理完一个目标值，已处理的目标前缀正好留在栈上。被跳过的数字刚入栈就弹出，不会改变旧前缀。

## Python 3 实现

```python
class Solution:
    def buildArray(self, target, n):
        answer = []
        next_value = 1
        for x in target:
            while next_value < x:
                answer.extend(("Push", "Pop"))
                next_value += 1
            answer.append("Push")
            next_value += 1
        return answer
```

时间为 O(t)，t 为目标末项，辅助空间为 O(1)，不含输出。

## 边界与验证

目标构造完成后立刻停止，不必读到 n。

本地通过 3 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 数组 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
