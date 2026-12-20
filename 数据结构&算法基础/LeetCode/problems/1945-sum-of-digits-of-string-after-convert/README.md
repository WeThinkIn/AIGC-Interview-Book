# 1945. 字符串转化后的各位数字之和

[力扣中国站原题](https://leetcode.cn/problems/sum-of-digits-of-string-after-convert/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

按字母表顺序把字母编码成数字，再进行 k 次数位求和，返回最终结果。

## 将字母编号直接拆位并完成第一次求和

每个字母的编号最多两位，直接把十位与个位累加作为第一次变换结果。后面只对当前数继续拆位求和。

## 为什么成立

拼接数字串再求各位和等于分别对每个编号求各位和再相加。第一步合并处理不会改变结果，后续按定义迭代即可。

## Python 3 实现

```python
class Solution:
    def getLucky(self, s, k):
        ans = 0
        for c in s:
            a, b = divmod(ord(c) - 96, 10)
            ans += a + b
        for _ in range(k - 1):
            if ans < 10:
                break
            ans = sum(map(int, str(ans)))
        return ans
```

时间为 O(n+k log(n+1))，辅助空间为 O(log(n+1))。

## 边界与验证

字母 a 的编号为一。结果小于十后再次求和不变，可以提前结束。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
