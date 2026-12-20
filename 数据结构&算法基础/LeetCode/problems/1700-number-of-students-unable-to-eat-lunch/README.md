# 1700. 无法吃午餐的学生数量

[力扣中国站原题](https://leetcode.cn/problems/number-of-students-unable-to-eat-lunch/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

学生不喜欢栈顶三明治时可排到队尾，求最终无法拿到午餐的人数。

## 只跟踪两种偏好的剩余人数

统计两种偏好的学生数量，按栈顶顺序依次处理三明治。如果还有人喜欢这一种就扣减相应人数，否则立即停止。

## 为什么成立

只要有喜欢当前三明治的学生，队伍轮转最终必然让其中一人到队首。若没人喜欢，轮转后状态完全重复，后面的三明治也无法取到。

## Python 3 实现

```python
class Solution:
    def countStudents(self, students, sandwiches):
        counts = [students.count(0), students.count(1)]
        for i, s in enumerate(sandwiches):
            if counts[s] == 0:
                return len(students) - i
            counts[s] -= 1
        return 0
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

停下时已取走的数量就是当前下标。全部分发成功返回零。

本地通过 2 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 队列 · 数组 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
