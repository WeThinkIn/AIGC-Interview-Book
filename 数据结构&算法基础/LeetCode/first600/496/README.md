# 496. 下一个更大元素 I

简单 · 算法 · [原题](https://leetcode.cn/problems/next-greater-element-i/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../495/README.md) · [下一题](../497/README.md)

对查询数组中的每个值，在第二数组中找它右侧第一个比它大的值。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/next-greater-element-i/submissions/764052398/) | 18/18 | 0 ms | 100.00% | 19.1 MB | 83.18% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 递减栈批量确定右侧首个较大值

按顺序扫描第二数组，将尚未找到答案的值保持为递减栈。每遇到较大元素，就为所有比它小的栈顶写入答案。

### 为什么成立

一个值在被弹出前，右侧所有已经扫描的数都无法让它出栈。当前数是第一次足够大的值，因此就是最近的较大元素。

时间复杂度为 `O(m+n)`，辅助空间为 `O(n)，n 为第二数组长度`。

### 边界条件

题设第二数组中元素互异，才可将数值本身作为字典键。留在栈中的元素没有答案。

### Python 3

```python
class Solution:
    def nextGreaterElement(self, nums1, nums2):
        nxt = {}
        stack = []
        for x in nums2:
            while stack and stack[-1] < x:
                nxt[stack.pop()] = x
            stack.append(x)
        return [nxt.get(x, -1) for x in nums1]
```

## C++ 与 Java 的实现细节

从右向左扫描第二组，弹掉所有不大于当前值的候选。剩下的栈顶是最近的更大元素。值互异，按值直接登记答案。期望时间 O(m+n)，空间 O(n)。

### C++

```cpp
class Solution {
public:
    vector<int> nextGreaterElement(vector<int>& nums1, vector<int>& nums2) {
        unordered_map<int, int> next;
        vector<int> st;
        for (auto it = nums2.rbegin(); it != nums2.rend(); it++) {
            while (!st.empty() && st.back() <= *it)
                st.pop_back();
            next[*it] = st.empty() ? -1 : st.back();
            st.push_back(*it);
        }
        vector<int> ans;
        for (int x : nums1)
            ans.push_back(next[x]);
        return ans;
    }
};
```

### Java

```java
class Solution {
    public int[] nextGreaterElement(int[] nums1, int[] nums2) {
        Map<Integer, Integer> next = new HashMap<>();
        int[] stack = new int[nums2.length];
        int len = 0;
        for (int i = nums2.length - 1; i >= 0; i--) {
            int x = nums2[i];
            while (len > 0 && stack[len - 1] <= x)
                len--;
            next.put(x, len == 0 ? -1 : stack[len - 1]);
            stack[len++] = x;
        }
        int[] ans = new int[nums1.length];
        for (int i = 0; i < ans.length; i++)
            ans[i] = next.get(nums1[i]);
        return ans;
    }
}
```

## 本地复核

Python 3 通过 2 + 65 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
