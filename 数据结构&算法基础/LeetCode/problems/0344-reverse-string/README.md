# 344. 反转字符串

[力扣中国站原题](https://leetcode.cn/problems/reverse-string/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0301-0400.md)

[本题判题记录](https://leetcode.cn/problems/reverse-string/submissions/764045394/)已核对 477/477 个用例。运行时间 0 ms，击败 **100.00%**，内存 23.4 MB，击败 5.04%。 [查看同语言对比](../../官方判题.md)

在原字符数组中颠倒全部字符的顺序。

## 原地交换对称字符

使用列表的原地反转操作，它将首尾对应元素交换并向中间推进。

## 为什么成立

下标 i 与 n−1−i 对应，交换每一对后各字符都到达镜像位置。奇数长度时中心字符留在原位。

## Python 3 实现

```python
class Solution:
    def reverseString(self, s):
        s.reverse()
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

调用会直接修改传入列表，方法无需返回数组。切片得到的反转副本会额外占用线性空间。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

双指针 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
