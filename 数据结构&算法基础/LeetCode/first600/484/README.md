# 484. 寻找排列

中等 · 算法 · [原题](https://leetcode.cn/problems/find-permutation/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../483/README.md) · [下一题](../485/README.md)

按升降标记构造字典序最小的 1 到 n 的排列。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0400-0499/0484.Find%20Permutation/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 按下降段倒序输出

遇到上升标记或结尾时，结束当前下降段，把尚未使用的最小一组连续数字倒序写入结果。

### 为什么成立

若当前必须连续下降 k 步，首位至少是未用数里的第 k+1 小。选择这个最小可行值后，后续 k 个位置的顺序也被唯一确定。

时间复杂度为 `O(n)`，辅助空间为 `O(1)，不计结果`。

### 边界条件

尾部下降段没有后继上升标记，需要在循环末尾主动输出。连续上升时每段只输出一个数字。

### Python 3

```python
class Solution:
    def findPermutation(self, s):
        out = []
        start = 1
        for i in range(len(s) + 1):
            if i == len(s) or s[i] == "I":
                out.extend(range(i + 1, start - 1, -1))
                start = i + 2
        return out
```

## C++ 与 Java 的实现细节

每遇到一段连续下降指令，就把恰好足够的一段最小未使用整数倒序输出。第一个被确定的位置已经取到了允许的最小值，后续同理。时间 O(n)，除结果外空间 O(1)。

### C++

```cpp
class Solution {
public:
    vector<int> findPermutation(string s) {
        int n = s.size();
        vector<int> ans;
        for (int i = 0; i <= n;) {
            int j = i;
            while (j < n && s[j] == 'D')
                j++;
            for (int v = j + 1; v >= i + 1; v--)
                ans.push_back(v);
            i = j + 1;
        }
        return ans;
    }
};
```

### Java

```java
class Solution {
    public int[] findPermutation(String s) {
        int n = s.length(), k = 0;
        int[] ans = new int[n + 1];
        for (int i = 0; i <= n;) {
            int j = i;
            while (j < n && s.charAt(j) == 'D')
                j++;
            for (int v = j + 1; v >= i + 1; v--)
                ans[k++] = v;
            i = j + 1;
        }
        return ans;
    }
}
```

## 本地复核

Python 3 通过 126 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
