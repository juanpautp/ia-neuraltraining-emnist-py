/** Enrutado por hash: #/kmeans · #/knn · #/mlp · #/comparativa (sin recargar; ver DESIGN.md §3). */
export type Route = "kmeans" | "knn" | "mlp" | "comparativa";

export interface RouteInfo {
  id: Route;
  label: string;
  /** Texto largo accesible/título. */
  title: string;
}

export const ROUTES: RouteInfo[] = [
  { id: "kmeans", label: "K-Means", title: "Módulo 1 · K-Means no supervisado" },
  { id: "knn", label: "KNN", title: "Módulo 2 · KNN supervisado" },
  { id: "mlp", label: "MLP", title: "Módulo 3 · MLP supervisado" },
  { id: "comparativa", label: "Comparativa", title: "Módulo 4 · Comparativa de modelos" },
];

export const routeHref = (r: Route): string => `#/${r}`;

export function currentRoute(): Route {
  const id = location.hash.replace(/^#\/?/, "").split(/[/?]/)[0];
  return (ROUTES.find((r) => r.id === id)?.id ?? "kmeans") as Route;
}

/** Llama a `fn` ahora y en cada cambio de ruta. Los hashes que no son rutas (p. ej. #lab) se ignoran. */
export function onRoute(fn: (r: Route, previous: Route | null) => void): void {
  let prev: Route | null = null;
  const apply = () => {
    const r = currentRoute();
    if (r === prev) return;
    fn(r, prev);
    prev = r;
  };
  window.addEventListener("hashchange", () => {
    if (/^#\/\w*/.test(location.hash) || location.hash === "") apply();
  });
  if (!/^#\/(kmeans|knn|mlp|comparativa)\b/.test(location.hash)) history.replaceState(null, "", routeHref("kmeans"));
  apply();
}
