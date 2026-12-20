# 9. 回文数

[力扣中国站原题](https://leetcode.cn/problems/palindrome-number/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0001-0100.md)

[本题判题记录](https://leetcode.cn/problems/palindrome-number/submissions/764033113/)已核对 11515/11515 个用例。运行时间 5 ms，击败 **74.79%**，内存 19.1 MB，击败 36.60%。 [查看同语言对比](../../官方判题.md)

判断十进制整数从左向右和从右向左读是否相同。

## 反转低位直到两段相遇

每次把原数的最后一位移到 suffix 末尾。剩余前缀不再大于已翻转后缀时停止，比较两段是否相等，或者后缀去掉一位后是否相等。

## 为什么成立

偶数位回文会在左右各取一半时相等，奇数位回文多移出一位中点。两种相等关系也都可以直接拼出回文。d 为十进制位数。

## Python 3 实现

```python
class Solution:
    def isPalindrome(self, x: int) -> bool:
        if x < 0 or (x and x % 10 == 0):
            return False
        suffix = 0
        while x > suffix:
            x, last = divmod(x, 10)
            suffix = 10 * suffix + last
        return x == suffix or x == suffix // 10
```

时间为 O(d)，辅助空间为 O(1)。

## 边界与验证

末尾是零的正整数若是回文就得以零开头，应先排除。整数 0 自身仍是回文。

本地通过 3 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
