# 246. 中心对称数

简单 · 算法 · [原题](https://leetcode.cn/problems/strobogrammatic-number/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../245/README.md) · [下一题](../247/README.md)

判断一个数字串旋转半周后是否与原串相同。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0200-0299/0246.Strobogrammatic%20Number/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 逐位核对旋转后的对称数码

建立有效数码的旋转映射。每个数码旋转之后都应当等于它在另一端的对称位置上的数码。

### 为什么成立

旋转半周同时交换顺序并改变数码形状。所有位置都符合映射时，旋转结果与原串逐位相等。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

六与九相互对应，不能单独处在奇数长度的中央。无映射的数字立即失配。

### Python 3

```python
class Solution:
    def isStrobogrammatic(self, num):
        pair = {"0": "0", "1": "1", "6": "9", "8": "8", "9": "6"}
        return all(pair.get(c) == num[-1 - i] for i, c in enumerate(num))
```

## C++ 与 Java 的实现细节

对称位置需要是一对能互相旋转的数字。映射表只保留 0、1、6、8、9，奇数长度的中间一位必须旋转后等于自己。时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    bool isStrobogrammatic(string num) {
        const string rev = "01----9-86";
        for (int i = 0, j = (int)num.size() - 1; i <= j; i++, j--)
            if (rev[num[i] - '0'] != num[j]) return false;
        return true;
    }
};
```

### Java

```java
class Solution {
    public boolean isStrobogrammatic(String num) {
        String rev = "01----9-86";
        for (int i = 0, j = num.length() - 1; i <= j; i++, j--)
            if (rev.charAt(num.charAt(i) - '0') != num.charAt(j)) return false;
        return true;
    }
}
```

## 本地复核

Python 3 通过 10000 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
