# LCR 191. 按规则计算统计结果

[力扣中国站原题](https://leetcode.cn/problems/gou-jian-cheng-ji-shu-zu-lcof/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

返回数组中每个位置以外其他全部元素的乘积。

## 先写左侧乘积，再乘上右侧乘积

第一遍从左到右，先写下当前元素左边所有数字的乘积，再乘入当前项。第二遍反向进行，把右侧乘积乘进结果。

## 为什么成立

某个位置之外的元素恰好分成严格左侧与严格右侧，两部分互不重叠。两次扫描都先使用累计量再更新，保证不会把当前元素算进去。

## Python 3 实现

```python
class Solution:
    def statisticalResult(self, arrayA):
        n = len(arrayA)
        result = [1] * n
        left = 1
        for i, x in enumerate(arrayA):
            result[i] = left
            left *= x
        right = 1
        for i in range(n - 1, -1, -1):
            result[i] *= right
            right *= arrayA[i]
        return result
```

时间为 O(n)，辅助空间为 O(1) 不含输出。

## 边界与验证

不依赖除法，因此有一个或多个零时仍然成立。空的前缀与后缀乘积都按一处理。

本地通过 1 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
