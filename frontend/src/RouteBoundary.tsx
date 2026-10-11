import { Component, type ReactNode } from "react";

export class RouteBoundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false };

  static getDerivedStateFromError() {
    return { failed: true };
  }

  render() {
    if (this.state.failed) return <div role="alert" className="notice">
      <p>This page could not be loaded. Refresh to try again.</p>
      <button type="button" onClick={() => window.location.reload()}>Refresh page</button>
    </div>;
    return this.props.children;
  }
}
