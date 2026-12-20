# 266. 回文排列

简单 · 算法 · [原题](https://leetcode.cn/problems/palindrome-permutation/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../265/README.md) · [下一题](../267/README.md)

判断能否将给定字符串重新排列成回文。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0200-0299/0266.Palindrome%20Permutation/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 通过集合翻转记录奇数频次

每遇到一个字符就翻转它在集合中的存在状态，扫描后检查剩余字符种数。

### 为什么成立

回文两侧字符成对出现，至多一个字符可以单独放到中间。反过来，只要奇数频次至多一种，其他所有字符都可以成对分配。

时间复杂度为 `O(n) 期望时间`，辅助空间为 `O(u)，u 为不同字符种数`。

### 边界条件

空串和单个字符都满足条件，字符大小写按原样处理。

### Python 3

```python
class Solution:
    def canPermutePalindrome(self, s):
        odd = set()
        for ch in s:
            if ch in odd:
                odd.remove(ch)
            else:
                odd.add(ch)
        return len(odd) <= 1
```

## C++ 与 Java 的实现细节

每读到一个字符就切换一次奇偶标记，同时更新奇数频次的种类数。回文排列至多允许一个字符落单。固定字符集下时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    bool canPermutePalindrome(string s) {
        bitset<256> odd;
        for (unsigned char c : s)
            odd.flip(c);
        return odd.count() <= 1;
    }
};
```

### Java

```java
class Solution {
    public boolean canPermutePalindrome(String s) {
        boolean[] odd = new boolean[256];
        int count = 0;
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            odd[c] = !odd[c];
            count += odd[c] ? 1 : -1;
        }
        return count <= 1;
    }
}
```

## 本地复核

Python 3 通过 363 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
