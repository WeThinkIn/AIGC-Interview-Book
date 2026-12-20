# 503. 下一个更大元素 II

中等 · 算法 · [原题](https://leetcode.cn/problems/next-greater-element-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../502/README.md) · [下一题](../504/README.md)

在环形数组里找每一项右侧最先遇到的更大值。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/next-greater-element-ii/submissions/764052750/) | 223/223 | 15 ms | 95.57% | 20.9 MB | 68.58% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 只在首轮入栈的循环单调栈

第一轮把未找到答案的下标按值不增压栈。第二轮只从数组开头补充候选值，不再加入新下标。

### 为什么成立

若 x 严格大于栈内某项，它上方的元素也都小于 x，因此可以连续弹出。这些位置在此前从未遇到更大值，第一次弹出即得到最近答案。

时间复杂度为 `O(n)`，辅助空间为 `O(n)`。

### 边界条件

相等时不能出栈。扫完整圈仍在栈中的位置没有更大的值。

### Python 3

```python
class Solution:
    def nextGreaterElements(self, nums):
        n = len(nums)
        out = [-1] * n
        stack = []
        for i, x in enumerate(nums):
            while stack and nums[stack[-1]] < x:
                out[stack.pop()] = x
            stack.append(i)
        for x in nums:
            while stack and nums[stack[-1]] < x:
                out[stack.pop()] = x
            if not stack:
                break
        return out
```

## C++ 与 Java 的实现细节

只让每个下标在第一圈入栈，第二圈负责给还没有答案的位置补上跨越末尾的更大元素。严格小于才弹栈，每个位置最多进出各一次。时间和空间 O(n)。

### C++

```cpp
class Solution {
public:
    vector<int> nextGreaterElements(vector<int>& nums) {
        int n = nums.size();
        vector<int> ans(n, -1), st;
        for (int i = 0; i < 2 * n; i++) {
            int x = nums[i % n];
            while (!st.empty() && nums[st.back()] < x) {
                ans[st.back()] = x;
                st.pop_back();
            }
            if (i < n) st.push_back(i);
        }
        return ans;
    }
};
```

### Java

```java
class Solution {
    public int[] nextGreaterElements(int[] nums) {
        int n = nums.length;
        int[] ans = new int[n], st = new int[n];
        Arrays.fill(ans, -1);
        int len = 0;
        for (int i = 0; i < 2 * n; i++) {
            int x = nums[i % n];
            while (len > 0 && nums[st[len - 1]] < x)
                ans[st[--len]] = x;
            if (i < n) st[len++] = i;
        }
        return ans;
    }
}
```

## 本地复核

Python 3 通过 2 + 50 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
